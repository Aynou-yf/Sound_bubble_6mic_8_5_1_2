"""
第二阶段 V2 训练入口：距离条件目标提取。

V2 改进（对应第一二阶段改进.md）：
  - MAG(4ch) 特征替代 13ch（消融实验证明 MAG-only 最优）
  - 2M 参数模型（base_ch=128, 12 blocks）
  - 距离辅助分类 loss：encoder 特征 → 距离类别，迫使模型学会"认距离"
  - 4mic 均值作为监督目标（比单 mic0 更干净）
  - 数据量扩大（150 段/session，约 4200 混合/epoch）
  - AMP 混合精度，batch=4（RTX4050 6GB 适配）

运行：
    python train.py --epochs 30 --batch_size 4
"""
import os
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import soundfile as sf
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from dataset import MixtureDataset
from model import DistanceConditionedEnhancer
from losses import si_sdr_loss, si_sdri, si_sdr, interference_suppression_db

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    in_sd, out_sd, sdri, isup = [], [], [], []
    for mixture, target, interf, label in loader:
        mixture = mixture.to(device)
        target = target.to(device)
        label_t = label.to(device).long()
        est, _ = model(mixture, label_t, length=target.shape[-1])
        ref = mixture[:, 0]  # 输入参考(混合 mic0)
        in_sd.append(si_sdr(ref, target).cpu())
        out_sd.append(si_sdr(est, target).cpu())
        sdri.append(si_sdri(est, ref, target).cpu())
        isup.append(interference_suppression_db(est, target).cpu())
    return (torch.cat(in_sd).mean().item(),
            torch.cat(out_sd).mean().item(),
            torch.cat(sdri).mean().item(),
            torch.cat(isup).mean().item())


def save_examples(model, ds, device, out_dir, n=3):
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for k in range(min(n, len(ds))):
            mixture, target, interf, label = ds[k]
            m = mixture.unsqueeze(0).to(device)
            est, _ = model(m, torch.tensor([label], dtype=torch.long, device=device),
                           length=target.shape[-1])
            est = est[0].cpu().numpy()
            sf.write(os.path.join(out_dir, f"ex{k}_label{label}_mixture_mic0.wav"),
                     mixture[0].numpy(), 16000)
            sf.write(os.path.join(out_dir, f"ex{k}_label{label}_target.wav"),
                     target.numpy(), 16000)
            sf.write(os.path.join(out_dir, f"ex{k}_label{label}_enhanced.wav"),
                     est, 16000)
    print(f"已保存 {n} 组音频示例到 {out_dir}  (mixture/target/enhanced 可试听对比)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=r"d:\ROBOT\Bubble_final _org\dataset")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--l1_weight", type=float, default=0.05,
                    help="L1 干扰抑制 loss 权重")
    ap.add_argument("--dist_loss_weight", type=float, default=0.1,
                    help="距离辅助分类 loss 权重")
    ap.add_argument("--ckpt", default=os.path.join(HERE, "best_v2.pt"))
    ap.add_argument("--no_amp", action="store_true", help="禁用混合精度")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}  AMP: {not args.no_amp}", flush=True)

    train_ds = MixtureDataset(args.data_root, "train")
    val_ds = MixtureDataset(args.data_root, "val")
    test_ds = MixtureDataset(args.data_root, "test")
    print(f"train mixtures: {len(train_ds)}", flush=True)
    print(f"val   mixtures: {len(val_ds)}", flush=True)
    print(f"test  mixtures: {len(test_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = DistanceConditionedEnhancer().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.3f}M  (V2: MAG 4ch, 12 blocks, dist auxiliary head)", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    use_amp = (not args.no_amp) and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)
    dist_criterion = nn.CrossEntropyLoss()

    best_val_sdri = -1e9
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, run_sdri, run_dist_acc, n = 0.0, 0.0, 0.0, 0
        for mixture, target, interf, label in train_loader:
            mixture = mixture.to(device)
            target = target.to(device)
            label_t = label.to(device).long()

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_amp):
                est, dist_logits = model(mixture, label_t, length=target.shape[-1])
                loss_sisdr = si_sdr_loss(est, target)
                loss_l1 = F.l1_loss(est, target) * args.l1_weight
                loss_dist = dist_criterion(dist_logits, label_t) * args.dist_loss_weight
                loss = loss_sisdr + loss_l1 + loss_dist

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                run_sdri += si_sdri(est, mixture[:, 0], target).mean().item() * mixture.size(0)
                run_dist_acc += (dist_logits.argmax(1) == label_t).float().mean().item() * mixture.size(0)
            run_loss += loss.item() * mixture.size(0)
            n += mixture.size(0)
        scheduler.step()

        in_sd, out_sd, val_sdri, val_isup = evaluate(model, val_loader, device)
        star = ""
        if val_sdri > best_val_sdri:
            best_val_sdri = val_sdri
            torch.save({"model": model.state_dict(), "val_sdri": val_sdri,
                        "epoch": epoch}, args.ckpt)
            star = " *"
        print(f"epoch {epoch:3d}/{args.epochs} | loss {run_loss/n:+.3f} | "
              f"train_SI-SDRi {run_sdri/n:+5.2f}dB | dist_acc {run_dist_acc/n*100:.1f}% | "
              f"val: in {in_sd:+5.2f} -> out {out_sd:+5.2f} | SI-SDRi {val_sdri:+5.2f}dB | "
              f"IS {val_isup:+5.2f}dB | lr {scheduler.get_last_lr()[0]:.1e} | "
              f"{time.time()-t0:.1f}s{star}", flush=True)

    print("\n=== 训练结束，加载最佳模型在 test 集评估 ===", flush=True)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"best ckpt: epoch {ck['epoch']}  val_SI-SDRi {ck['val_sdri']:+.2f}dB", flush=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    in_sd, out_sd, sdri, isup = evaluate(model, test_loader, device)
    print(f"\nTEST  输入SI-SDR {in_sd:+.2f}dB  ->  输出SI-SDR {out_sd:+.2f}dB", flush=True)
    print(f"TEST  SI-SDRi (提升)      = {sdri:+.2f}dB", flush=True)
    print(f"TEST  干扰/失真抑制(IS)   = {isup:+.2f}dB", flush=True)
    print(f"\n说明: SI-SDRi 越高表示定距增强越有效(华为目标 ≥10dB)；", flush=True)
    print(f"      IS 越高表示输出越接近目标(残差越小)。", flush=True)

    save_examples(model, test_ds, device, os.path.join(HERE, "examples_v2"), n=3)
    print(f"\ncheckpoint: {args.ckpt}", flush=True)


if __name__ == "__main__":
    main()
