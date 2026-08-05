"""
第二阶段数据集：用真实 4-mic 录音在线混合生成“伪多人”定距提取样本。

样本构造（对应优化实施方案第 4 节）：
    target     : 某说话人在距离 d_t 的录音片段 (4 mic)
    interferer : 另一段距离 d_i != d_t 的录音片段 (4 mic)  <-- 距离是唯一区分线索
    mixture    = target + interf * snr_gain           (4 mic)
    target_wav = target 的 mic0                       (监督目标)
    distance_id = d_t 的类别 (0/1/2)

关键：干扰距离与目标不同，且随机地可能比目标更近或更远 ——
迫使模型必须依赖 distance 条件来选择目标，而不是简单取最大能量。

内存策略：录音单段最长 1240s，全部载入会爆内存。这里只在初始化时
流式读一次算 VAD 起点并缓存起点列表（共享），__getitem__ 用 soundfile
按起点/帧数现读 2s 片段，内存占用极低。
"""
import os
import importlib.util
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
from numpy.lib.stride_tricks import sliding_window_view

_HERE = os.path.dirname(os.path.abspath(__file__))
_STAGE1 = os.path.normpath(os.path.join(_HERE, "..", "distance_test"))


def _load_stage1(modname, rel):
    spec = importlib.util.spec_from_file_location(modname, os.path.join(_STAGE1, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_s1 = _load_stage1("_s1_dataset", "dataset.py")
_scan_sessions = _s1._scan_sessions
DIST_LABEL = _s1.DIST_LABEL

DISTANCES = (0.5, 1.0, 3.0)

# 目标说话人按 split 隔离（防泄露）；干扰者固定从训练池抽
TARGET_SPLIT = {"train": {0, 1, 2, 3}, "val": {4}, "test": {5}}
INTERFERER_SPEAKERS = {0, 1, 2, 3}

# 模块级缓存：combined 路径 -> VAD 起点列表（跨 train/val/test 共享，避免重复扫描）
_STARTS_CACHE = {}
# 模块级缓存：(combined, start) -> 2s 片段 [4, win]。只缓存被选中的小片段（非整段录音），
# 首轮后命中内存，消除磁盘 I/O 瓶颈；峰值约 1-2GB，不会爆内存。
_SEG_CACHE = {}


def _combined_path(session):
    folder = os.path.dirname(session["chans"][0])
    return os.path.join(folder, session["base"] + ".wav")


def _get_starts(combined, win, hop, vad_rel, cap, min_samples, rng):
    key = (combined, win, hop, vad_rel, cap, min_samples)
    if key in _STARTS_CACHE:
        return _STARTS_CACHE[key]
    audio, _ = sf.read(combined, dtype="float32", always_2d=True)  # [T, 4] 一次性流式读
    T = audio.shape[0]
    starts = []
    if T >= max(win, min_samples):
        sig = audio.mean(1)
        sw = sliding_window_view(sig, win)[::hop]
        if sw.shape[0] > 0:
            rms = np.sqrt((sw ** 2).mean(1))
            peak = rms.max() + 1e-12
            active = rms > vad_rel * peak
            s = (np.arange(sw.shape[0]) * hop)[active]
            if len(s) > cap:
                s = rng.choice(s, cap, replace=False)
            starts = s.tolist()
    _STARTS_CACHE[key] = starts
    return starts


def _scale_to_snr(target, interf, snr_db, eps=1e-8):
    """返回缩放 gain（标量），使 interferer 相对 target 达到 snr_db（按 mic0 能量）。

    返回标量而非缩放后的数组：gain 由 mic0 能量计算，再由调用方乘到全部 4 通道。
    """
    pt = float((target ** 2).mean()) + eps
    pi = float((interf ** 2).mean()) + eps
    gain = np.sqrt(pt / pi) * (10.0 ** (-snr_db / 20.0))
    return float(gain)


class MixtureDataset(Dataset):
    def __init__(self, root, split, sr=16000, win_sec=2.0, hop_sec=1.0,
                 vad_rel=0.10, max_seg_per_session=80, snr_range=(-5.0, 15.0),
                 min_session_sec=5.0, seed=42):
        self.sr = sr
        self.win = int(win_sec * sr)
        self.hop = int(hop_sec * sr)
        self.snr_range = snr_range
        self.split = split
        self.rng = np.random.RandomState(seed + (hash(split) % 100000))

        target_speakers = TARGET_SPLIT[split]
        all_speakers = target_speakers | INTERFERER_SPEAKERS
        all_sessions = _scan_sessions(root, all_speakers, DISTANCES)
        self.sessions = all_sessions

        target_sids = [i for i, s in enumerate(all_sessions) if s["speaker"] in target_speakers]
        interf_sids = [i for i, s in enumerate(all_sessions) if s["speaker"] in INTERFERER_SPEAKERS]

        min_samples = int(min_session_sec * sr)
        self.target_index = []          # (sid, start, distance_label)
        for sid in target_sids:
            s = self.sessions[sid]
            for st in _get_starts(_combined_path(s), self.win, self.hop, vad_rel,
                                  max_seg_per_session, min_samples, self.rng):
                self.target_index.append((sid, st, s["label"]))

        self.interf_by_dist = {0: [], 1: [], 2: []}   # distance_label -> [(sid, start)]
        for sid in interf_sids:
            s = self.sessions[sid]
            for st in _get_starts(_combined_path(s), self.win, self.hop, vad_rel,
                                  max_seg_per_session, min_samples, self.rng):
                self.interf_by_dist[s["label"]].append((sid, st))

    def __len__(self):
        return len(self.target_index)

    def _seg(self, sid, st):
        combined = _combined_path(self.sessions[sid])
        key = (combined, st)
        cached = _SEG_CACHE.get(key)
        if cached is not None:
            return cached
        seg, _ = sf.read(combined, start=st, frames=self.win,
                         dtype="float32", always_2d=True)  # [win, 4]
        seg = np.ascontiguousarray(seg.T)  # [4, win]
        if seg.shape[1] < self.win:  # 末尾补零
            pad = np.zeros((4, self.win - seg.shape[1]), dtype=np.float32)
            seg = np.concatenate([seg, pad], axis=1)
        _SEG_CACHE[key] = seg
        return seg

    def __getitem__(self, idx):
        t_sid, t_st, label = self.target_index[idx % len(self.target_index)]
        target = self._seg(t_sid, t_st)                     # [4, win]

        other_dists = [d for d in (0, 1, 2) if d != label]
        interf_dist = int(self.rng.choice(other_dists))
        pool = self.interf_by_dist[interf_dist]
        i_sid, i_st = pool[self.rng.randint(len(pool))]
        interf = self._seg(i_sid, i_st)                      # [4, win]

        snr_db = float(self.rng.uniform(*self.snr_range))
        gain = _scale_to_snr(target[0], interf[0], snr_db)
        interf = interf * gain                          # 全 4 通道同增益

        mixture = target + interf                            # [4, win]
        # V2: target 用 4mic 均值（比单 mic0 更干净，类似 beamformed 参考）
        target_wav = target.mean(0).astype(np.float32)
        interf_wav = interf[0].astype(np.float32)
        return (torch.from_numpy(mixture.copy()),
                torch.from_numpy(target_wav.copy()),
                torch.from_numpy(interf_wav.copy()),
                label)


if __name__ == "__main__":
    ds = MixtureDataset(r"d:\ROBOT\Bubble_final _org\dataset", "train")
    print("train mixtures:", len(ds))
    m, t, i, l = ds[0]
    print("mixture", tuple(m.shape), "target", tuple(t.shape), "label", l)
