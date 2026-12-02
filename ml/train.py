"""Fine-tune MobileNetV3-small to score 'ulcer-like appearance' (binary).

Usage: python -m ml.train --data data/dfu --epochs 15
Data layout: data/dfu/{train,val,test}/{healthy,ulcer}/*.jpg
Pretrained ImageNet weights are downloaded by torchvision on first run (needs internet).
"""
import argparse
import json
import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from ml.common import CLASSES, build_model, eval_transform, save_checkpoint, train_transform
from ml.metrics import auc_roc, threshold_for_sensitivity


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.extend(torch.sigmoid(model(x.to(device)).squeeze(1)).cpu().tolist())
        ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dfu")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--target_sens", type=float, default=0.90)
    ap.add_argument("--out", default="models/foot_cls.pt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = datasets.ImageFolder(f"{a.data}/train", train_transform(a.size))
    va = datasets.ImageFolder(f"{a.data}/val", eval_transform(a.size))
    assert tr.classes == CLASSES, f"expected folders {CLASSES}, got {tr.classes}"
    tl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=2)
    vl = DataLoader(va, batch_size=a.bs, num_workers=2)

    labels = np.array(tr.targets)
    pos_weight = torch.tensor([(labels == 0).sum() / max((labels == 1).sum(), 1)],
                              dtype=torch.float32, device=device)
    model = build_model(pretrained=True).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)

    best, history = -1.0, []
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in tl:
            x, y = x.to(device), y.float().to(device)
            opt.zero_grad()
            loss = loss_fn(model(x).squeeze(1), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        yv, pv = predict(model, vl, device)
        auc = auc_roc(yv, pv)
        history.append({"epoch": ep, "train_loss": tot / len(tr), "val_auc": auc})
        print(history[-1])
        if auc > best:                       # model selection on VAL only, never on test
            best = auc
            thr = threshold_for_sensitivity(yv, pv, a.target_sens)
            save_checkpoint(a.out, model, a.size, thr,
                            {"val_auc": auc, "target_sensitivity": a.target_sens})
    json.dump({"best_val_auc": best, "history": history, "args": vars(a)},
              open(a.out.replace(".pt", "_train.json"), "w"), indent=2)
    print(f"Saved best model (val AUC {best:.3f}) to {a.out}")


if __name__ == "__main__":
    main()
