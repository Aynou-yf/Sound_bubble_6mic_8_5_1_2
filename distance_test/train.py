"""
第一阶段：距离特征可分性验证 —— 训练入口。

流程：
    1. 按 speaker 划分 train/val/test（避免说话人/房间泄露）
    2. GPU 上提取 IPD/ILD/MAG(13ch) 特征
    3. 轻量 CNN 三分类（0.5m / 1m / 3m）
    4. 训练 + 保存最佳 val 模型 + 在 test 上评估（准确率/混淆矩阵/F1）

运行：
    python train.py --epochs 50 --batch_size 64
"""
import os
import sys
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import DistanceDataset, LABEL_NAME, NUM_CLASSES
from feature import extract_features
from model import DistanceClassifier
from evaluate import evaluate_model, interpret

HERE = os.path.dirname(os.path.abspath(__file__))


def make_loader(ds, batch_size, shuffle):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=True, drop_last=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=r"d:\ROBOT\Bubble_final _org\dataset")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "best.pt"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    # ---------- 数据 ----------
    train_ds = DistanceDataset(args.data_root, "train")
    val_ds = DistanceDataset(args.data_root, "val")
    test_ds = DistanceDataset(args.data_root, "test")
    print(f"train: {len(train_ds)} segs  counts={train_ds.label_counts()}", flush=True)
    print(f"val  : {len(val_ds)} segs  counts={val_ds.label_counts()}", flush=True)
    print(f"test : {len(test_ds)} segs  counts={test_ds.label_counts()}", flush=True)
    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        print("ERROR: 某个 split 数据为空，检查 data_root。", flush=True)
        sys.exit(1)

    train_loader = make_loader(train_ds, args.batch_size, shuffle=True)
    val_loader = make_loader(val_ds, args.batch_size, shuffle=False)
    test_loader = make_loader(test_ds, args.batch_size, shuffle=False)

    # ---------- 模型 ----------
    model = DistanceClassifier(in_channels=13, num_classes=NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.3f}M", flush=True)

    # 类别权重（应对轻微不平衡）
    counts = train_ds.label_counts()
    total = sum(counts.values())
    weights = torch.tensor([total / (NUM_CLASSES * counts.get(i, 1))
                            for i in range(NUM_CLASSES)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                           eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    # ---------- 训练 ----------
    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, n_seen, n_correct = 0.0, 0, 0
        for audio, label in train_loader:
            audio = audio.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                feat = extract_features(audio)
                logit = model(feat)
                loss = criterion(logit, label)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item() * audio.size(0)
            n_seen += audio.size(0)
            n_correct += (logit.argmax(1) == label).sum().item()
        scheduler.step()

        # val
        val_acc, _, _ = evaluate_model(model, val_loader, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"model": model.state_dict(),
                        "val_acc": best_val_acc, "epoch": epoch}, args.ckpt)
            star = " *"
        else:
            star = ""
        print(f"epoch {epoch:3d}/{args.epochs} | loss {run_loss/n_seen:.4f} | "
              f"train_acc {n_correct/n_seen*100:.2f}% | val_acc {val_acc*100:.2f}% | "
              f"lr {scheduler.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s{star}", flush=True)

    # ---------- 测试 ----------
    print("\n=== 训练结束，加载最佳模型在 test 上评估 ===", flush=True)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"best ckpt: epoch {ck['epoch']}  val_acc {ck['val_acc']*100:.2f}%", flush=True)
    acc, cm, report = evaluate_model(model, test_loader, device)
    print(report, flush=True)
    print("\n结论：" + interpret(acc), flush=True)


if __name__ == "__main__":
    main()
