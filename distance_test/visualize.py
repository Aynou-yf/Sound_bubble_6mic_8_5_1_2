"""
t-SNE 可视化：验证三组特征在 2D 空间中是否能形成距离聚类。

对应计划文档 Stage A 输出要求：
    "3. t-SNE 建议增加。看：距离是否形成三个聚类。"

对三组特征（MAG 4ch / MAG+ILD 7ch / 13ch）分别做 t-SNE 降维：
    1. 提取 test 集(speaker 5)全部样本的特征
    2. 时间维平均 → [C, 257] → flatten → [C*257] 向量
    3. t-SNE 降到 2D，按距离着色绘制散点图

运行：
    python visualize.py
输出：
    tsne_features.png  (3 子图并排对比)
"""
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dataset import DistanceDataset, LABEL_NAME
from feature import extract_features

DATA_ROOT = r"d:\ROBOT\Bubble_final _org\dataset"

# 与 ablation.py 一致的特征子集定义
FEATURE_SETS = {
    "MAG (4ch)":          {"channels": slice(9, 13),  "n_ch": 4},
    "MAG+ILD (7ch)":      {"channels": slice(6, 13),  "n_ch": 7},
    "MAG+ILD+IPD (13ch)": {"channels": slice(0, 13),  "n_ch": 13},
}

COLORS = {0: "#e74c3c", 1: "#2ecc71", 2: "#3498db"}  # 红/绿/蓝
MARKERS = {0: "o", 1: "s", 2: "^"}                     # 圆/方/三角


def collect_features(device):
    """提取 test 集全部样本的特征，返回 {name: (features[N, D], labels[N])}。"""
    ds = DistanceDataset(DATA_ROOT, "test")
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    print(f"test samples: {len(ds)}  counts={ds.label_counts()}", flush=True)

    all_feats = {name: [] for name in FEATURE_SETS}
    all_labels = []

    with torch.no_grad():
        for audio, label in loader:
            audio = audio.to(device)
            feat13 = extract_features(audio)  # [B, 13, F, T']
            for name, config in FEATURE_SETS.items():
                sub = feat13[:, config["channels"]]           # [B, C, F, T']
                pooled = sub.mean(dim=-1)                     # [B, C, F] 时间平均
                flat = pooled.reshape(sub.size(0), -1)        # [B, C*F]
                all_feats[name].append(flat.cpu().numpy())
            all_labels.append(label.numpy())

    all_labels = np.concatenate(all_labels)
    results = {}
    for name in FEATURE_SETS:
        feats = np.concatenate(all_feats[name], axis=0)
        results[name] = (feats, all_labels)
    return results


def run_tsne_and_plot(results, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle("t-SNE 可视化：三组特征的距离可分性 (test: speaker 5)", fontsize=14, fontweight="bold")

    for idx, (name, (feats, labels)) in enumerate(results.items()):
        print(f"  t-SNE: {name}  input dim={feats.shape[1]}  N={feats.shape[0]}", flush=True)
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, init="pca", learning_rate="auto")
        embedded = tsne.fit_transform(feats)  # [N, 2]

        ax = axes[idx]
        for label_id in range(3):
            mask = labels == label_id
            ax.scatter(embedded[mask, 0], embedded[mask, 1],
                       c=COLORS[label_id], marker=MARKERS[label_id],
                       label=LABEL_NAME[label_id], alpha=0.6, s=20, edgecolors="none")
        ax.set_title(name, fontsize=12)
        ax.legend(fontsize=9, loc="best")
        ax.set_xlabel("t-SNE dim 1")
        ax.set_ylabel("t-SNE dim 2")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n已保存: {out_path}", flush=True)


def compute_cluster_separation(results):
    """计算每组特征的类内/类间距离比，量化聚类质量。"""
    print("\n=== 聚类质量量化（类内紧凑度 / 类间分离度）===", flush=True)
    print(f"{'特征':>20} {'类内方差':>10} {'类间距离':>10} {'分离比':>10}", flush=True)
    print("-" * 55)
    for name, (feats, labels) in results.items():
        centroids = []
        intra_var = 0.0
        for label_id in range(3):
            mask = labels == label_id
            cls_feats = feats[mask]
            centroid = cls_feats.mean(axis=0)
            centroids.append(centroid)
            intra_var += ((cls_feats - centroid) ** 2).sum(axis=1).mean()
        intra_var /= 3.0
        # 类间距离：3 个质心两两距离的平均
        inter_dists = []
        for i in range(3):
            for j in range(i + 1, 3):
                inter_dists.append(np.linalg.norm(centroids[i] - centroids[j]))
        inter_dist = np.mean(inter_dists)
        ratio = inter_dist / (intra_var + 1e-8)
        print(f"{name:>20} {intra_var:>10.2f} {inter_dist:>10.2f} {ratio:>10.2f}", flush=True)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    print("提取 test 集特征...", flush=True)
    results = collect_features(device)
    compute_cluster_separation(results)
    out_path = os.path.join(HERE, "tsne_features.png")
    run_tsne_and_plot(results, out_path)
    print("\n完成。t-SNE 图片已保存，可查看距离是否形成三个聚类。", flush=True)
