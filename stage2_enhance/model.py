"""
第二阶段 V2：距离条件目标提取 (Distance-Conditioned Target Extraction)。

V2 改进（对应第一二阶段改进.md）：
  1. 特征：MAG(4ch) 替代 13ch（消融实验证明 MAG-only 96.56% > 13ch 89.33%）
  2. 模型：base_ch=128, 12 blocks ≈ 2M 参数（V1 仅 0.278M）
  3. 距离辅助分类头：encoder 特征 → 距离类别，迫使模型学会"认距离"
  4. mask 2*sigmoid [0,2] 可放大
  5. GroupNorm 替代 BatchNorm

RTX4050 6GB 适配：
  - AMP FP16, batch=4, 约 1.7GB 显存占用
  - 2M 参数（远低于 20M 上限，是 V1 的 7 倍）
"""
import os
import importlib.util

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_STAGE1 = os.path.normpath(os.path.join(_HERE, "..", "distance_test"))


def _load_stage1(modname, rel):
    spec = importlib.util.spec_from_file_location(modname, os.path.join(_STAGE1, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_feat = _load_stage1("_s1_feature", "feature.py")
stft_4mic = _feat.stft_4mic
_mag_phase = _feat._mag_phase
N_FFT = _feat.N_FFT
HOP = _feat.HOP

WIN_LENGTH = N_FFT
EPS = 1e-8


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: 由距离向量生成 gamma/beta 调制特征通道。"""

    def __init__(self, cond_dim, feat_ch):
        super().__init__()
        self.to_gamma = nn.Linear(cond_dim, feat_ch)
        self.to_beta = nn.Linear(cond_dim, feat_ch)

    def forward(self, x, cond):
        g = self.to_gamma(cond).unsqueeze(-1).unsqueeze(-1)
        b = self.to_beta(cond).unsqueeze(-1).unsqueeze(-1)
        return g * x + b


class TFiLMBlock(nn.Module):
    """Conv2d + GroupNorm + FiLM + ReLU + 残差。"""

    def __init__(self, ch, cond_dim, dilation=(1, 1), n_groups=8):
        super().__init__()
        pad = (dilation[0], dilation[1])
        self.conv = nn.Conv2d(ch, ch, 3, padding=pad, dilation=dilation)
        self.gn = nn.GroupNorm(min(n_groups, ch), ch)
        self.film = FiLM(cond_dim, ch)
        self.act = nn.ReLU()

    def forward(self, x, cond):
        y = self.conv(x)
        y = self.gn(y)
        y = self.film(y, cond)
        y = self.act(y)
        return x + y


class DistanceConditionedEnhancer(nn.Module):
    """
    V2 模型：MAG(4ch) → 8×TFiLMBlock(64ch) → mask + 距离分类头。

    forward 返回 (est_wav, dist_logits)，训练时 dist_logits 用于辅助 loss。
    RTX4050 适配：base_ch=64, 8 blocks, batch=16, AMP → ~90s/epoch
    """
    def __init__(self, in_ch=4, num_distance=3, emb_dim=64, base_ch=64,
                 n_blocks=8):
        super().__init__()
        self.dist_emb = nn.Embedding(num_distance, emb_dim)
        self.proj = nn.Linear(emb_dim, emb_dim)
        self.act_emb = nn.ReLU()

        self.in_conv = nn.Conv2d(in_ch, base_ch, 1)
        dilations = [(1, 1), (1, 2), (1, 4), (1, 8),
                     (1, 1), (1, 2), (1, 4), (1, 8)]
        self.blocks = nn.ModuleList([
            TFiLMBlock(base_ch, emb_dim, dilation=dilations[i])
            for i in range(n_blocks)
        ])
        # mask 预测头
        self.out_conv = nn.Conv2d(base_ch, 1, 1)
        # 距离辅助分类头：从特征全局池化后预测距离类别
        self.dist_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_ch, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, num_distance),
        )
        self.window = torch.hann_window(WIN_LENGTH)

    def _build_feat(self, mag, phase):
        """V2: 只用 MAG(4ch)，不再计算 IPD/ILD（消融实验证明 MAG-only 最优）。"""
        feats = [torch.log(mag[:, i] + EPS) for i in range(mag.shape[1])]
        return torch.stack(feats, dim=1)  # [B, 4, F, T']

    def forward(self, mixture, distance_id, length=None):
        """
        mixture: [B, 4, T]  distance_id: [B]
        return: (est_wav [B, T], dist_logits [B, num_distance])
        """
        B, M, T = mixture.shape
        device = mixture.device
        win = self.window.to(device)
        X = stft_4mic(mixture)            # [B,4,F,T'] complex
        mag, phase = _mag_phase(X)        # [B,4,F,T']

        feat = self._build_feat(mag, phase)   # [B,4,F,T']

        cond = self.act_emb(self.proj(self.dist_emb(distance_id)))  # [B, emb_dim]
        h = self.in_conv(feat)
        for blk in self.blocks:
            h = blk(h, cond)

        # mask 范围 [0, 2]
        mask = 2.0 * torch.sigmoid(self.out_conv(h))[:, 0]   # [B, F, T']

        # 距离辅助分类
        dist_logits = self.dist_head(h)   # [B, num_distance]

        ref_mag, ref_phase = mag[:, 0], phase[:, 0]
        est_mag = mask * ref_mag
        est_complex = torch.complex(est_mag * torch.cos(ref_phase),
                                    est_mag * torch.sin(ref_phase))
        if length is None:
            length = T
        est_wav = torch.istft(est_complex, n_fft=N_FFT, hop_length=HOP,
                              win_length=WIN_LENGTH, window=win,
                              center=True, length=length)
        return est_wav, dist_logits


if __name__ == "__main__":
    m = DistanceConditionedEnhancer()
    n = sum(p.numel() for p in m.parameters())
    mix = torch.randn(2, 4, 32000)
    did = torch.tensor([0, 2], dtype=torch.long)
    est, logits = m(mix, did)
    print(f"out: {tuple(est.shape)}  dist_logits: {tuple(logits.shape)}  params: {n/1e6:.3f}M")
