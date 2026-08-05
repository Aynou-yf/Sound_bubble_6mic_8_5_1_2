"""
自包含 SI-SDR / SI-SDRi 指标与损失（不依赖 asteroid/torchaudio）。

SI-SDR (Scale-Invariant SDR):
    s_target = <est, target> / <target, target> * target
    e_noise  = est - s_target
    SI-SDR = 10 * log10( ||s_target||^2 / ||e_noise||^2 )
"""
import torch


def si_sdr(est, target, eps=1e-8):
    """est, target: [B, T] -> SI-SDR (dB) [B]"""
    est = est - est.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    dot = (est * target).sum(dim=-1, keepdim=True)
    t_energy = (target * target).sum(dim=-1, keepdim=True) + eps
    scale = dot / t_energy
    s_target = scale * target
    e_noise = est - s_target
    ratio = (s_target * s_target).sum(dim=-1) / ((e_noise * e_noise).sum(dim=-1) + eps)
    return 10.0 * torch.log10(ratio + eps)


def si_sdr_loss(est, target, eps=1e-8):
    """负 SI-SDR，作为训练损失（标量）。"""
    return -si_sdr(est, target, eps).mean()


def si_sdri(est, mixture_ref, target, eps=1e-8):
    """SI-SDR improvement = SI-SDR(est,target) - SI-SDR(mixture_ref,target)。单位 dB，[B]。"""
    return si_sdr(est, target, eps) - si_sdr(mixture_ref, target, eps)


def interference_suppression_db(est, target, eps=1e-8):
    """干扰抑制：估计相对 target 的残差能量，相对于一个参考(1.0)的 dB。

    这里用 10*log10( ||target||^2 / ||est-target||^2 ) 作为输出“干净度”指标，
    数值越大表示残差(含干扰+失真)越小。仅供监控，非严格 SIR。
    """
    num = (target * target).sum(dim=-1)
    den = ((est - target) ** 2).sum(dim=-1) + eps
    return 10.0 * torch.log10(num / den + eps)
