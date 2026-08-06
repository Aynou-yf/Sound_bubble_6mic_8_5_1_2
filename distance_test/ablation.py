"""
第一阶段消融实验：MAG / ILD / IPD / MAG+ILD / MAG+ILD+IPD 五组特征对比。

目的（对应第一二阶段改进.md Step 1）：
    回答"4mic 数据里距离信息到底来自哪个特征？"
    - MAG(4ch): 纯能量/混响 → 验证能量距离
    - ILD(3ch): 纯能量差异 → 验证 ILD 单独能力
    - IPD(6ch): 纯相位差异 → 验证 IPD 单独能力
    - MAG+ILD(7ch): 能量+阵列差异 → 验证空间辅助
    - MAG+ILD+IPD(13ch): 论文完整特征 → 验证论文方法

运行：
    python ablation.py
输出：
    五组实验的 test accuracy / confusion matrix / F1 汇总对比表
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dataset import DistanceDataset, LABEL_NAME, NUM_CLASSES
from feature import extract_features
from model import DistanceClassifier

DATA_ROOT = r"d:\ROBOT\Bubble_final _org\dataset"

# 特征子集定义：channel indices into the 13ch feature
#   ch 0-5: IPD (6ch), ch 6-8: ILD (3ch), ch 9-12: MAG (4ch)
FEATURE_SETS = {
    "IPD":          {"channels": slice(0, 6),   "n_ch": 6,  "desc": "纯相位差异"},
    "ILD":          {"channels": slice(6, 9),   "n_ch": 3,  "desc": "纯能量差异"},
    "MAG":          {"channels": slice(9, 13),  "n_ch": 4,  "desc": "纯能量/混响"},
    "MAG+ILD":      {"channels": slice(6, 13),  "n_ch": 7,  "desc": "能量+阵列差异"},
    "MAG+ILD+IPD":  {"channels": slice(0, 13),  "n_ch": 13, "desc": "论文完整特征"},
}


def select_feat(audio, ch_slice):
    """提取13ch特征后选取子集。"""
    feat = extract_features(audio)  # [B,13,F,T']
    return feat[:, ch_slice]         # [B, n_ch, F, T']


@torch.no_grad()
def evaluate(model, loader, device, ch_slice):
    model.eval()
    y_true, y_pred = [], []
    for audio, label in loader:
        audio = audio.to(device, non_blocking=True)
        feat = select_feat(audio, ch_slice)
        pred = model(feat).argmax(1).cpu().numpy()
        y_pred.extend(pred.tolist())
        y_true.extend(label.numpy().tolist())
    # confusion matrix
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    acc = float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0
    f1s = []
    for i in range(NUM_CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
    macro_f1 = float(np.mean(f1s))
    return acc, macro_f1, cm


def run_experiment(name, config, epochs=30, batch_size=64):
    """运行单组消融实验，返回 test accuracy / macro-F1 / confusion matrix。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ch_slice = config["channels"]
    n_ch = config["n_ch"]

    print(f"\n{'='*60}")
    print(f"实验: {name} ({n_ch}ch) — {config['desc']}")
    print(f"{'='*60}", flush=True)

    train_ds = DistanceDataset(DATA_ROOT, "train")
    val_ds = DistanceDataset(DATA_ROOT, "val")
    test_ds = DistanceDataset(DATA_ROOT, "test")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = DistanceClassifier(in_channels=n_ch, num_classes=NUM_CLASSES).to(device)
    counts = train_ds.label_counts()
    total = sum(counts.values())
    weights = torch.tensor([total / (NUM_CLASSES * counts.get(i, 1))
                            for i in range(NUM_CLASSES)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_val_acc = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, n_seen, n_correct = 0.0, 0, 0
        for audio, label in train_loader:
            audio = audio.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                feat = select_feat(audio, ch_slice)
                logit = model(feat)
                loss = criterion(logit, label)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item() * audio.size(0)
            n_seen += audio.size(0)
            n_correct += (logit.argmax(1) == label).sum().item()
        scheduler.step()

        val_acc, _, _ = evaluate(model, val_loader, device, ch_slice)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            star = " *"
        else:
            star = ""
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"  epoch {epoch:3d}/{epochs} | loss {run_loss/n_seen:.4f} | "
                  f"train_acc {n_correct/n_seen*100:.2f}% | val_acc {val_acc*100:.2f}% | "
                  f"{time.time()-t0:.1f}s{star}", flush=True)

    # test
    model.load_state_dict(best_state)
    test_acc, test_f1, cm = evaluate(model, test_loader, device, ch_slice)
    print(f"\n  TEST: accuracy={test_acc*100:.2f}%  Macro-F1={test_f1*100:.2f}%", flush=True)
    print(f"  Confusion matrix (rows=true, cols=pred):", flush=True)
    header = "         " + " ".join(f"{LABEL_NAME[j]:>6}" for j in range(NUM_CLASSES))
    print(f"  {header}", flush=True)
    for i in range(NUM_CLASSES):
        row = " ".join(f"{cm[i,j]:>6}" for j in range(NUM_CLASSES))
        print(f"  {LABEL_NAME[i]:>9} {row}", flush=True)

    return {"name": name, "n_ch": n_ch, "test_acc": test_acc, "test_f1": test_f1, "cm": cm}


def main():
    print("=" * 60)
    print("第一阶段消融实验：IPD / ILD / MAG / MAG+ILD / MAG+ILD+IPD")
    print("目的：确定 4mic 数据中距离信息来自哪个特征")
    print("=" * 60, flush=True)

    results = []
    for name, config in FEATURE_SETS.items():
        r = run_experiment(name, config, epochs=30, batch_size=64)
        results.append(r)

    # 汇总对比表
    print("\n" + "=" * 60)
    print("消融实验汇总对比")
    print("=" * 60)
    print(f"{'特征':>16} {'通道数':>6} {'Test Acc':>10} {'Macro-F1':>10} {'结论':>20}")
    print("-" * 70)
    for r in results:
        if r["test_acc"] > 0.80:
            conclusion = "特征有效(>80%)"
        elif r["test_acc"] > 0.60:
            conclusion = "可用(60-80%)"
        elif r["test_acc"] > 0.40:
            conclusion = "弱相关(40-60%)"
        else:
            conclusion = "不足(<40%)"
        print(f"{r['name']:>16} {r['n_ch']:>6}ch {r['test_acc']*100:>9.2f}% {r['test_f1']*100:>9.2f}% {conclusion:>20}")
    print("-" * 70)

    # 决策建议
    best = max(results, key=lambda r: r["test_acc"])
    print(f"\n最佳特征: {best['name']} ({best['n_ch']}ch) — accuracy={best['test_acc']*100:.2f}%")
    print(f"建议: Stage2 使用 {best['name']} 作为输入特征")


if __name__ == "__main__":
    main()
