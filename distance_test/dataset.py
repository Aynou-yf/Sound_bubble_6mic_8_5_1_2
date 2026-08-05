"""
距离分类数据集。

数据组织：dataset/speaker_{id}_{dis}_{ts}/ch_raw{0..3}_*.wav
    - 4 个原始 mic 通道，16kHz mono
    - 文件名直接编码 speaker 与 distance，不依赖 metadata.csv（其路径指向原始 D:\\XDU 位置）

划分原则（实施方案要求按 session 划分，禁止随机切片）：
    这里更严格地按 speaker 划分，避免模型记住说话人/房间/环境。
        train : speaker 0,1,2,3
        val   : speaker 4
        test  : speaker 5

VAD：静音片段不含空间距离信息，会用相对能量阈值过滤掉，只保留有语音的 1s 窗口。
每个 session 最多取 max_windows_per_session 个窗口，避免长录音 dominates。
"""
import os
import re
import glob

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
from numpy.lib.stride_tricks import sliding_window_view

# 距离 -> 标签
DIST_LABEL = {0.5: 0, 1.0: 1, 3.0: 2}
LABEL_NAME = {0: "0.5m", 1: "1m", 2: "3m"}
NUM_CLASSES = 3

SPEAKER_SPLIT = {
    "train": {0, 1, 2, 3},
    "val": {4},
    "test": {5},
}


def _scan_sessions(root, speakers, distances=(0.5, 1.0, 3.0)):
    """扫描本地文件夹，返回 session 列表。"""
    sessions = []
    pat = re.compile(r"speaker_(\d+)_(0\.5|1\.0|1|3\.0|3)_(\d+)")
    for f in sorted(glob.glob(os.path.join(root, "speaker_*"))):
        if not os.path.isdir(f):
            continue
        base = os.path.basename(f)
        m = pat.match(base)
        if not m:
            continue
        spk = int(m.group(1))
        if spk not in speakers:
            continue
        dis = float(m.group(2))
        if dis not in distances:
            continue
        chans = []
        ok = True
        for c in range(4):
            p = os.path.join(f, f"ch_raw{c}_{base}.wav")
            if not os.path.exists(p):
                ok = False
                break
            chans.append(p)
        if not ok:
            continue
        sessions.append({"chans": chans, "label": DIST_LABEL[dis],
                         "speaker": spk, "base": base})
    return sessions


class DistanceDataset(Dataset):
    def __init__(self, root, split, sr=16000, win_sec=1.0, hop_sec=0.5,
                 vad_rel=0.10, max_windows_per_session=300, seed=42,
                 min_session_sec=5.0):
        self.sr = sr
        self.win = int(win_sec * sr)
        self.hop = int(hop_sec * sr)
        self.split = split
        self.sessions = _scan_sessions(root, SPEAKER_SPLIT[split])
        self._cache = {}           # sid -> [4, T] float32
        self.index = []            # (sid, start_sample, label)
        rng = np.random.RandomState(seed)
        min_samples = int(min_session_sec * sr)

        for sid, s in enumerate(self.sessions):
            audio = self._load_session(sid)
            T = audio.shape[1]
            if T < max(self.win, min_samples):
                continue
            # 向量化 VAD：mic 平均能量滑窗 RMS
            sig = audio.mean(0)
            sw = sliding_window_view(sig, self.win)[::self.hop]  # [nwin, win]
            if sw.shape[0] == 0:
                continue
            rms = np.sqrt((sw ** 2).mean(1))
            peak = rms.max() + 1e-12
            active = rms > vad_rel * peak
            starts = (np.arange(sw.shape[0]) * self.hop)[active]
            if len(starts) > max_windows_per_session:
                starts = rng.choice(starts, max_windows_per_session, replace=False)
            for st in starts:
                self.index.append((sid, int(st), s["label"]))

    def _load_session(self, sid):
        if sid in self._cache:
            return self._cache[sid]
        s = self.sessions[sid]
        chans = []
        for p in s["chans"]:
            x, _ = sf.read(p, dtype="float32")  # [T]
            chans.append(x)
        # 对齐长度（各通道理论等长，保险起见取最短）
        minlen = min(c.shape[0] for c in chans)
        audio = np.stack([c[:minlen] for c in chans], axis=0)  # [4, T]
        self._cache[sid] = audio
        return audio

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        sid, st, label = self.index[idx]
        audio = self._load_session(sid)
        seg = audio[:, st:st + self.win]  # [4, win]
        if seg.shape[1] < self.win:
            pad = np.zeros((4, self.win - seg.shape[1]), dtype=np.float32)
            seg = np.concatenate([seg, pad], axis=1)
        return torch.from_numpy(seg.copy()), label

    def label_counts(self):
        c = {}
        for _, _, l in self.index:
            c[l] = c.get(l, 0) + 1
        return c
