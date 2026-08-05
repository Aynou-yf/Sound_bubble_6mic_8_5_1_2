"""
特征提取结果说明 / 可视化检查。

从真实数据中各取若干 1s 片段，提取 IPD/ILD/MAG(13ch) 特征，
打印各通道的统计量，并跨 0.5m/1m/3m 对比，直观展示距离信息落在哪。
"""
import os
import numpy as np
import torch
import soundfile as sf

from feature import extract_features, stft_4mic, compute_ipd, compute_ild, compute_mag
from dataset import DistanceDataset, LABEL_NAME

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = r"d:\ROBOT\Bubble_final _org\dataset"


def gather_segments(ds, n_per_class=8):
    """从数据集中每个距离类各取 n 段 1s 音频。"""
    by_label = {0: [], 1: [], 2: []}
    for i in range(len(ds)):
        seg, lab = ds[i]
        if len(by_label[lab]) < n_per_class:
            by_label[lab].append(seg)
        if all(len(v) >= n_per_class for v in by_label.values()):
            break
    return {l: torch.stack(v) for l, v in by_label.items()}


def stats(t):
    return float(t.mean()), float(t.std()), float(t.min()), float(t.max())


def main():
    print(f"device: {DEVICE}\n")
    # 用 train 集扫描，速度快且数据多
    ds = DistanceDataset(DATA_ROOT, "train")
    print(f"train sessions: {len(ds.sessions)} | segments: {len(ds)}\n")

    segs = gather_segments(ds, n_per_class=8)

    # ---------- 1. 特征结构说明 ----------
    print("=" * 64)
    print("1. 特征结构（单段 1s 音频 = 16000 samples）")
    print("=" * 64)
    demo = segs[0][:1].to(DEVICE)  # [1,4,16000]
    X = stft_4mic(demo)
    feat = extract_features(demo)
    print(f"  输入 audio       : {tuple(demo.shape)}  [B, 4mic, T=16000]")
    print(f"  STFT 复数谱 X    : {tuple(X.shape)}  [B, 4mic, F={X.shape[-2]}, T'={X.shape[-1]}]")
    print(f"    n_fft=512, hop=128, hann窗, center=True  -> F=257, T'=126")
    print(f"  最终 feature     : {tuple(feat.shape)}  [B, 13, F, T']")
    print(f"    IPD = 6 ch  (mic0 vs mic1/2/3, 各 cos+sin)")
    print(f"    ILD = 3 ch  (mic0 vs mic1/2/3, 20*log10|ref|/|xi|)")
    print(f"    MAG = 4 ch  (4 个 mic 的 log |X|)")
    print()

    # ---------- 2. 各通道在单段上的统计 ----------
    print("=" * 64)
    print("2. 单段(0.5m)各通道统计  (mean / std / min / max)")
    print("=" * 64)
    names = ([f"IPD_cos_m0m{i}" for i in (1, 2, 3)] +
             [f"IPD_sin_m0m{i}" for i in (1, 2, 3)] +
             [f"ILD_m0m{i}" for i in (1, 2, 3)] +
             [f"MAG_m{i}" for i in (0, 1, 2, 3)])
    f0 = feat[0]  # [13, F, T']
    for c in range(13):
        mu, sd, mn, mx = stats(f0[c])
        print(f"  ch{c:2d} {names[c]:16s}  mean={mu:+7.3f}  std={sd:6.3f}  "
              f"min={mn:+7.3f}  max={mx:+7.3f}")
    print()

    # ---------- 3. 跨距离对比（关键：距离信息落在哪） ----------
    print("=" * 64)
    print("3. 跨距离对比（每类 8 段平均）  —— 看哪些通道随距离变化")
    print("=" * 64)
    feat_by_label = {}
    for lab, seg in segs.items():
        feat_by_label[lab] = extract_features(seg.to(DEVICE))  # [8,13,F,T']

    # 对每段做频时平均，得到每段 13 维向量，再按类平均
    print(f"\n  {'channel':18s} {'0.5m':>10} {'1m':>10} {'3m':>10}  说明")
    print("  " + "-" * 70)
    notes = {
        6: "ILD: 距离越远，各mic能量比趋近(阵列孔径<<距离)",
        7: "ILD",
        8: "ILD",
        9: "MAG: 距离越远能量越低(距离衰减) <- 关键",
        10: "MAG <- 关键",
        11: "MAG <- 关键",
        12: "MAG <- 关键",
    }
    for c in range(13):
        means = []
        for lab in (0, 1, 2):
            v = feat_by_label[lab][:, c].mean(dim=(1, 2))  # 每段平均 -> [8]
            means.append(v.mean().item())
        note = notes.get(c, "IPD: 相位差(主要含方向/角度信息)")
        print(f"  ch{c:2d} {names[c]:16s} {means[0]:+10.3f} {means[1]:+10.3f} {means[2]:+10.3f}  {note}")

    # ---------- 4. MAG/ILD 单调性检查 ----------
    print("\n" + "=" * 64)
    print("4. 距离单调性检查（MAG 应随距离下降，ILD 绝对值应随距离下降）")
    print("=" * 64)
    for c in range(9, 13):
        vals = [feat_by_label[l][:, c].mean().item() for l in (0, 1, 2)]
        mono = "单调↓" if vals[0] > vals[1] > vals[2] else "非单调"
        print(f"  {names[c]}: 0.5m={vals[0]:+.3f}  1m={vals[1]:+.3f}  3m={vals[2]:+.3f}  -> {mono}")
    for c in (6, 7, 8):
        vals = [feat_by_label[l][:, c].abs().mean().item() for l in (0, 1, 2)]
        mono = "|ILD|↓" if vals[0] > vals[1] > vals[2] else "非单调"
        print(f"  |{names[c]}|: 0.5m={vals[0]:.3f}  1m={vals[1]:.3f}  3m={vals[2]:.3f}  -> {mono}")

    print("\n说明：MAG(log|X|) 随距离下降 = 声压距离衰减；ILD 随距离变小 = ")
    print("远场时各 mic 到声源距离差相对总距离变小，声道能量差趋零。")
    print("这两类特征是距离分类器能区分 0.5/1/3m 的主要来源。")


if __name__ == "__main__":
    main()
