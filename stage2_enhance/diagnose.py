"""诊断脚本：检查 Stage2 数据集的 SNR / SI-SDR 为什么是 38dB 而非 ~5dB。"""
import os, sys
import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dataset import MixtureDataset, _combined_path, _scan_sessions, DISTANCES, TARGET_SPLIT, INTERFERER_SPEAKERS
from losses import si_sdr, si_sdri

root = r"d:\ROBOT\Bubble_final _org\dataset"

# 1. 检查 combined 文件格式
print("="*60)
print("1. 检查 combined WAV 文件格式")
print("="*60)
sessions = _scan_sessions(root, {0,1,2,3}, DISTANCES)
s0 = sessions[0]
combined = _combined_path(s0)
info = sf.info(combined)
print(f"  combined: {combined}")
print(f"  channels={info.channels}, samplerate={info.samplerate}, frames={info.frames}, duration={info.frames/info.samplerate:.1f}s")
print(f"  subtype: {info.subtype}")

# 2. 比较 combined 各通道 vs ch_raw 文件
print("\n" + "="*60)
print("2. 比较 combined 各通道 vs ch_raw 文件")
print("="*60)
audio_c, sr_c = sf.read(combined, dtype="float32", always_2d=True)  # [T, 4]
print(f"  combined shape: {audio_c.shape}")
for ch in range(4):
    raw_path = s0["chans"][ch]
    raw, sr_r = sf.read(raw_path, dtype="float32")
    diff = np.abs(audio_c[:, ch] - raw).max()
    print(f"  combined[:,{ch}] vs ch_raw{ch}: max_diff={diff:.6f}  combined_rms={np.sqrt((audio_c[:,ch]**2).mean()):.6f}  raw_rms={np.sqrt((raw**2).mean()):.6f}")

# 3. 构造数据集，检查样本
print("\n" + "="*60)
print("3. 检查 MixtureDataset 样本")
print("="*60)
ds = MixtureDataset(root, "train")
print(f"  train mixtures: {len(ds)}")

si_sdrs = []
si_sdrs_raw = []
for i in range(20):
    mixture, target, interf, label = ds[i]
    m = mixture.unsqueeze(0)
    t = target.unsqueeze(0)
    ref = mixture[0].unsqueeze(0)
    sd = si_sdr(ref, t).item()
    # 检查 target 和 interf 的能量
    t_energy = float((target ** 2).mean())
    i_energy = float((interf ** 2).mean())
    m_energy = float((mixture[0] ** 2).mean())
    ratio = 10 * np.log10((t_energy + 1e-12) / (i_energy + 1e-12))
    si_sdrs.append(sd)
    si_sdrs_raw.append(ratio)
    if i < 5:
        print(f"  sample {i}: label={label} | target_rms={np.sqrt(t_energy):.6f} interf_rms={np.sqrt(i_energy):.6f} "
              f"ratio={ratio:+.2f}dB | SI-SDR(mix,target)={sd:+.2f}dB")

print(f"\n  20 samples: mean SI-SDR = {np.mean(si_sdrs):+.2f}dB, mean energy_ratio = {np.mean(si_sdrs_raw):+.2f}dB")
print(f"  SI-SDR range: [{min(si_sdrs):+.2f}, {max(si_sdrs):+.2f}]")

# 4. 检查 VAD 选出的片段是否有问题
print("\n" + "="*60)
print("4. 检查 target 和 interferer 片段内容")
print("="*60)
# 手动取一个 target 和 interferer 片段
t_sid, t_st, t_label = ds.target_index[0]
t_seg = ds._seg(t_sid, t_st)  # [4, win]
# 找一个 interferer
other_dists = [d for d in (0, 1, 2) if d != t_label]
i_pool = ds.interf_by_dist[other_dists[0]]
i_sid, i_st = i_pool[0]
i_seg = ds._seg(i_sid, i_st)  # [4, win]
print(f"  target: speaker={ds.sessions[t_sid]['speaker']}, dist={ds.sessions[t_sid]['label']}, start={t_st}")
print(f"    seg shape: {t_seg.shape}, mic0 rms={np.sqrt((t_seg[0]**2).mean()):.6f}, max={np.abs(t_seg[0]).max():.6f}")
print(f"  interf: speaker={ds.sessions[i_sid]['speaker']}, dist={ds.sessions[i_sid]['label']}, start={i_st}")
print(f"    seg shape: {i_seg.shape}, mic0 rms={np.sqrt((i_seg[0]**2).mean()):.6f}, max={np.abs(i_seg[0]).max():.6f}")

# 5. 检查是否 target 和 interf 来自同一文件
print(f"\n  target combined: {_combined_path(ds.sessions[t_sid])}")
print(f"  interf combined: {_combined_path(ds.sessions[i_sid])}")
print(f"  same file? {_combined_path(ds.sessions[t_sid]) == _combined_path(ds.sessions[i_sid])}")
