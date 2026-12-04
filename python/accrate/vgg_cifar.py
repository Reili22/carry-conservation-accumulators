"""Second architecture for the CIFAR-10 study: a plain VGG-style network without shortcuts.

VGG-8: [32, 32, M, 64, 64, M, 128, 128, M, 256, 256], 3x3 convolutions with BN and ReLU, global
average pooling and one FC layer. Accumulation lengths reach K = 256*9 = 2304 (ResNet-20: 576).
Training, data, INT8 quantization, calibration and the serial accumulators are those of resnet20.py
and cnn_accumulate.py; only the forward pass differs.

  python vgg_cifar.py train --epochs 40
  python vgg_cifar.py eval --designs exact round_7 ... --compensate calibrated --n 1000 --out vgg_cal.jsonl
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import resnet20 as R  # noqa: E402
from cnn_accumulate import (Accumulator, QNet, best_preloads, calibrated_preloads, fold,  # noqa: E402
                            qnet_forward, quant_w, residue_histograms)

CFG = [32, 32, "M", 64, 64, "M", 128, 128, "M", 256, 256]
CKPT = Path(__file__).with_name("vgg8_cifar10.pt")


class VGG8(nn.Module):
    def __init__(self, classes=10):
        super().__init__()
        self.convs, self.bns, self.pool_after = nn.ModuleList(), nn.ModuleList(), set()
        cin = 3
        for v in CFG:
            if v == "M":
                self.pool_after.add(len(self.convs) - 1)
                continue
            self.convs.append(nn.Conv2d(cin, v, 3, 1, 1, bias=False))
            self.bns.append(nn.BatchNorm2d(v))
            cin = v
        self.fc = nn.Linear(cin, classes)

    def forward(self, x):
        for i, (c, b) in enumerate(zip(self.convs, self.bns)):
            x = F.relu(b(c(x)))
            if i in self.pool_after:
                x = F.max_pool2d(x, 2)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


class QVGG(QNet):
    """Integer VGG-8 forward pass; conv() and the FC accumulation are QNet's."""

    def __init__(self, model, calib):
        self.layers = {}
        for i, (c, b) in enumerate(zip(model.convs, model.bns)):
            w, bias = fold(c, b)
            wq, sw = quant_w(w)
            self.layers[f"c{i}"] = dict(wq=wq.long(), sw=sw, bias=bias, stride=1)
        wq, sw = quant_w(model.fc.weight.detach())
        self.layers["fc"] = dict(wq=wq.long(), sw=sw, bias=model.fc.bias.detach())
        self.model = model
        self.act_scale = {}
        self._calibrate(calib)

    def forward(self, x, acc, calibrate=False, stats=None):
        y = x
        for i in range(len(self.model.convs)):
            y = F.relu(self.conv(f"c{i}", y, acc, calibrate, stats))
            if i in self.model.pool_after:
                y = F.max_pool2d(y, 2)
        y = F.adaptive_avg_pool2d(y, 1).flatten(1)
        L = self.layers["fc"]
        xq, sa = self._qa("fc", y, calibrate)
        if calibrate or acc is None:
            out = xq @ L["wq"].T
        else:
            acc.layer = "fc"
            out = acc.run(xq[:, j, None] * L["wq"][None, :, j] for j in range(xq.shape[1]))
        return out.double() * sa * L["sw"].double()[None, :] + L["bias"].double()[None, :]


def train(epochs, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    xtr, ytr = R.load_cifar(True)
    xte, yte = R.load_cifar(False)
    model = VGG8()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    bs = 128
    steps = epochs * (len(xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.2, total_steps=steps, pct_start=0.25)
    log = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), generator=g)
        t0 = time.time()
        for b in range(len(xtr) // bs):
            idx = perm[b * bs:(b + 1) * bs]
            loss = F.cross_entropy(model(R.augment(xtr[idx], g)), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        log.append({"epoch": ep + 1, "test_acc": R.evaluate(model, xte, yte), "sec": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        torch.save({"state_dict": model.state_dict(), "log": log, "seed": seed}, CKPT)


def evaluate(designs, n, bs, compensate, out):
    model = VGG8()
    model.load_state_dict(torch.load(CKPT, weights_only=True)["state_dict"])
    model.eval()
    xtr, _ = R.load_cifar(True)
    xte, yte = R.load_cifar(False)
    g = torch.Generator().manual_seed(1)
    calib = xtr[torch.randperm(len(xtr), generator=g)[:500]]  # same calibration rule as ResNet-20
    with torch.no_grad():
        qnet = QVGG(model, calib)
        xs, ys = xte[:n], yte[:n]
        float_acc = (model(xs).argmax(1) == ys).float().mean().item()
        hist = residue_histograms(qnet, calib) if compensate.startswith("calibrated") else None
        for d in designs:
            t0 = time.time()
            pre = ({"calibrated": calibrated_preloads, "calibrated_best": best_preloads}[compensate](d, hist)
                   if compensate.startswith("calibrated") else None)
            acc = None if d == "int8_exact_ref" else Accumulator(d, compensate, pre)
            preds = []
            for i in range(0, n, bs):
                if acc is not None:
                    acc._K = None
                preds.append(qnet_forward(qnet, xs[i:i + bs], acc, None).argmax(1))
            preds = torch.cat(preds)
            row = {"design": d, "arch": "vgg8", "compensate": compensate, "n": n,
                   "top1": (preds == ys).float().mean().item(), "float_top1": float_acc,
                   "preds": preds.tolist(), "preloads": pre, "sec": time.time() - t0}
            with open(Path(__file__).with_name(out), "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(d, compensate, round(row["top1"], 4), round(row["sec"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--designs", nargs="+")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=50)
    ap.add_argument("--compensate", choices=["none", "uniform", "calibrated", "calibrated_best"],
                    default="calibrated")
    ap.add_argument("--out", default="vgg_cal.jsonl")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("ACC_THREADS", 12)))
    if a.cmd == "train":
        train(a.epochs, a.seed)
    else:
        evaluate(a.designs, a.n, a.bs, a.compensate, a.out)
