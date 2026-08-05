"""
距离特征提取（复用论文 IPD / ILD / MAG 空间特征）。

设计要点：
- STFT 在 GPU 上批量计算，避免 CPU 瓶颈。
- 输入 audio: [B, 4, T]  (4 mic, 16kHz)
- STFT 输出 X: [B, 4, F, T'] (complex)
- 特征输出: [B, 13, F, T']
    IPD: 6 ch  (3 mic-pair * {cos, sin})
    ILD: 3 ch  (3 mic-pair)
    MAG: 4 ch  (4 mic log-magnitude)
"""
import torch

# STFT 参数（与实施方案一致）
N_FFT = 512
HOP = 128
WIN_LENGTH = 512


def stft_4mic(audio, n_fft=N_FFT, hop=HOP, win_length=WIN_LENGTH):
    """audio: [B, M, T] -> complex X: [B, M, F, T']"""
    B, M, T = audio.shape
    device = audio.device
    window = torch.hann_window(win_length, device=device)
    x = audio.reshape(B * M, T)
    X = torch.stft(
        x, n_fft=n_fft, hop_length=hop, win_length=win_length,
        window=window, center=True, normalized=False, return_complex=True,
    )  # [B*M, F, T']
    X = X.reshape(B, M, X.shape[-2], X.shape[-1])
    return X


def _mag_phase(X):
    """复数谱 -> (幅度, 相位)。

    注意：不使用 torch.angle / torch.abs 作用于 complex tensor，
    因为它们在 CUDA 上会触发 NVRTC JIT（本机缺少 nvrtc-builtins64_124.dll）。
    改为从 real/imag 用标准实数算子计算，结果等价且无 JIT 依赖。
    """
    real = X.real
    imag = X.imag
    mag = torch.sqrt(real * real + imag * imag)
    phase = torch.atan2(imag, real)
    return mag, phase


def compute_ipd(X, eps=1e-8):
    """X: [B, M, F, T'] -> ipd feats [B, 6, F, T']

    以 mic0 为参考，对 mic1/2/3 取相位差，输出 cos/sin。
    """
    mag, phase = _mag_phase(X)
    ref = phase[:, 0]
    feats = []
    for i in range(1, X.shape[1]):
        ipd = ref - phase[:, i]
        feats.append(torch.cos(ipd))
        feats.append(torch.sin(ipd))
    return torch.stack(feats, dim=1)


def compute_ild(X, eps=1e-8):
    """X: [B, M, F, T'] -> ild feats [B, 3, F, T']

    ILD = 20 * log10(|ref| / |Xi|)
    """
    mag, _ = _mag_phase(X)
    ref = mag[:, 0]
    feats = []
    for i in range(1, X.shape[1]):
        ild = 20.0 * torch.log10((ref + eps) / (mag[:, i] + eps))
        feats.append(ild)
    return torch.stack(feats, dim=1)


def compute_mag(X, eps=1e-8):
    """X: [B, M, F, T'] -> log magnitude feats [B, 4, F, T']"""
    mag, _ = _mag_phase(X)
    feats = [torch.log(mag[:, i] + eps) for i in range(X.shape[1])]
    return torch.stack(feats, dim=1)


def extract_features(audio, eps=1e-8):
    """audio: [B, 4, T] -> feature: [B, 13, F, T'] (IPD+ILD+MAG)"""
    X = stft_4mic(audio)
    ipd = compute_ipd(X, eps)
    ild = compute_ild(X, eps)
    mag = compute_mag(X, eps)
    return torch.cat([ipd, ild, mag], dim=1)  # [B, 13, F, T']


if __name__ == "__main__":
    # 自检：确认通道数与形状
    a = torch.randn(2, 4, 16000)
    f = extract_features(a)
    print("feature shape:", tuple(f.shape))  # 期望 (2, 13, 257, 126)
    assert f.shape[1] == 13
    print("OK: 13 channels (IPD=6, ILD=3, MAG=4)")
