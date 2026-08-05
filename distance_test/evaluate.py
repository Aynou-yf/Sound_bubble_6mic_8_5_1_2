"""
评估：准确率、混淆矩阵、每类 Precision/Recall/F1。

独立运行（加载 checkpoint 测试）：
    python evaluate.py --checkpoint distance_test/best.pt
"""
import argparse
import numpy as np
import torch

from dataset import DistanceDataset, LABEL_NAME, NUM_CLASSES
from feature import extract_features
from model import DistanceClassifier


def confusion_matrix_and_report(y_true, y_pred, num_classes=NUM_CLASSES):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    lines = []
    lines.append("Confusion matrix (rows=true, cols=pred):")
    header = "true\\pred " + " ".join(f"{LABEL_NAME[j]:>6}" for j in range(num_classes))
    lines.append(header)
    for i in range(num_classes):
        row = " ".join(f"{cm[i,j]:>6}" for j in range(num_classes))
        lines.append(f"{LABEL_NAME[i]:>9} {row}")
    acc = float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0
    lines.append(f"\nOverall accuracy: {acc*100:.2f}%  (random=33.33%)")
    lines.append("\nPer-class metrics:")
    lines.append(f"{'class':>6} {'prec':>7} {'rec':>7} {'f1':>7} {'support':>8}")
    f1s = []
    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        sup = cm[i, :].sum()
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
        lines.append(f"{LABEL_NAME[i]:>6} {prec*100:6.2f}% {rec*100:6.2f}% {f1*100:6.2f}% {sup:>8}")
    lines.append(f"Macro-F1: {np.mean(f1s)*100:.2f}%")
    return acc, cm, "\n".join(lines)


def interpret(acc):
    """根据实施方案的判断标准解读。"""
    if acc < 0.40:
        return "距离信息不足 (<40%)：当前阵列空间特征难以分离距离。"
    if acc < 0.60:
        return "弱距离相关 (40-60%)：存在微弱距离信息，但不够稳定。"
    if acc < 0.80:
        return "存在明显距离信息 (60-80%)：IPD/ILD/MAG 可分离距离，可进入下一阶段。"
    return "特征有效 (>80%)：距离信息可被强分离，建议直接进入定距增强模型。"


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for audio, label in loader:
        audio = audio.to(device, non_blocking=True)
        feat = extract_features(audio)
        logit = model(feat)
        pred = logit.argmax(1).cpu().numpy()
        y_pred.extend(pred.tolist())
        y_true.extend(label.numpy().tolist() if torch.is_tensor(label) else list(label))
    return confusion_matrix_and_report(y_true, y_pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--data_root", default=r"d:\ROBOT\Bubble_final _org\dataset")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = DistanceDataset(args.data_root, "test")
    loader = torch.utils.data.DataLoader(test_ds, batch_size=args.batch_size,
                                         shuffle=False, num_workers=0)
    print(f"test segments: {len(test_ds)}  counts={test_ds.label_counts()}")

    model = DistanceClassifier().to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
    acc, cm, report = evaluate_model(model, loader, device)
    print(report)
    print("\n结论：" + interpret(acc))


if __name__ == "__main__":
    main()
