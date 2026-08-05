"""
第二阶段独立评估：加载 checkpoint，在 test 集算 SI-SDRi / IS，并保存音频示例。

运行：
    python evaluate.py --checkpoint best.pt
"""
import os
import argparse
import torch
from torch.utils.data import DataLoader

from dataset import MixtureDataset
from model import DistanceConditionedEnhancer
from train import evaluate, save_examples

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=r"d:\ROBOT\Bubble_final _org\dataset")
    ap.add_argument("--checkpoint", default=os.path.join(HERE, "best.pt"))
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = MixtureDataset(args.data_root, "test")
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"test mixtures: {len(test_ds)}", flush=True)

    model = DistanceConditionedEnhancer().to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"loaded: epoch {ck['epoch']}  val_SI-SDRi {ck['val_sdri']:+.2f}dB", flush=True)

    in_sd, out_sd, sdri, isup = evaluate(model, loader, device)
    print(f"\nTEST  输入SI-SDR {in_sd:+.2f}dB  ->  输出SI-SDR {out_sd:+.2f}dB")
    print(f"TEST  SI-SDRi (提升)      = {sdri:+.2f}dB")
    print(f"TEST  干扰/失真抑制(IS)   = {isup:+.2f}dB")

    save_examples(model, test_ds, device, os.path.join(HERE, "examples"), n=3)


if __name__ == "__main__":
    main()
