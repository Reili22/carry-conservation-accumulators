"""Revision (reviewer 3, minor 1): does conditioning on the number N of nonzero products also explain the
accumulated-error variance of state-aware cells, for which a zero operand still advances the low state?

For each conv layer and 24 test images (exact activations, as mse_sparsity_diag.py), each design's
accumulated error S_K = sum(q c_i + z_i - x_i - u_i) is simulated bit-exactly from its (z, c) tables, starting
from the cleared state, and its variance over outputs is compared with three Theorem 3 predictions:
  pooled  iid residues with the layer's pooled law (zeros included), K steps
  steps   conditional on N: K iid steps, residue 0 with prob. 1-N/K, else the law of nonzero products
          (zero operands still step the chain)
  skip    conditional on N: N iid steps with the law of nonzero products (zero operands skipped; the
          decomposition used for the quantizer references in the paper)
Mixture over N: Var = E_N[Var(S|N)] + Var_N(E[S|N]).  Writes cnn_state_diag_<dataset>.json.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from cnn_accumulate import QNet  # noqa: E402
from resnet20 import CKPT, CLASSES, ResNet20, load_cifar  # noqa: E402
from theory import low_tables, moments  # noqa: E402

torch.set_num_threads(int(os.environ.get("ACC_THREADS", 8)))
DESIGNS = sys.argv[1:] or ["trunc_4", "round_5", "loa_5", "evo_add8u_0E2", "evo_add8u_6QU", "evo_add8u_2LL",
                           "ama5_4", "ama5_5", "ama2_4"]
MAXBINS = 64


def mixture(stats, weights):
    m = np.array([s[0] for s in stats]); v = np.array([s[1] for s in stats]); w = weights / weights.sum()
    return float((w * (v + m * m)).sum() - (w * m).sum() ** 2)


def nbins(n):
    """Distinct N values, binned to at most MAXBINS (bin mean) with their counts."""
    vals, cnt = np.unique(n, return_counts=True)
    if len(vals) <= MAXBINS:
        return vals.astype(int), cnt.astype(float)
    edges = np.quantile(n, np.linspace(0, 1, MAXBINS + 1))
    idx = np.clip(np.searchsorted(edges, n, side="right") - 1, 0, MAXBINS - 1)
    out_v, out_c = [], []
    for b in range(MAXBINS):
        sel = n[idx == b]
        if len(sel):
            out_v.append(int(round(sel.mean()))); out_c.append(len(sel))
    return np.array(out_v), np.array(out_c, float)


def analyse(name, p, tabs, out):
    K = p.shape[1]
    nz = p != 0
    n = nz.sum(1).flatten().numpy()
    for d, (k, z, c) in tabs.items():
        q = 1 << k
        r = p & (q - 1)
        zt, ct = torch.from_numpy(z.ravel().astype(np.int64)), torch.from_numpy(c.ravel().astype(np.int64))
        x = torch.zeros_like(r[:, 0])
        S = torch.zeros_like(x)
        for j in range(K):
            u = r[:, j]
            idx = x * q + u
            xn = zt[idx]
            S += q * ct[idx] + xn - x - u
            x = xn
        meas = float(S.double().var())
        if meas == 0:
            continue
        pooled = np.bincount(r.flatten().numpy(), minlength=q).astype(float)
        hnz = np.bincount(r[nz].numpy(), minlength=q).astype(float)
        vals, w = nbins(n)
        pz = moments(z, c, [K], pmf=pooled)[K][1]
        st = []
        for N in vals:
            pmf = hnz / hnz.sum() * (N / K)
            pmf[0] += 1 - N / K
            st.append(moments(z, c, [K], pmf=pmf)[K])
        steps = mixture(st, w)
        mo = moments(z, c, [int(v) for v in vals if v > 0], pmf=hnz)
        sk = mixture([mo[int(v)] if v > 0 else (0.0, 0.0) for v in vals], w)
        out.setdefault(d, []).append({"layer": name, "K": K, "meas_var": meas, "pooled": pz / meas,
                                      "steps": steps / meas, "skip": sk / meas})
        print(d, name, K, f"pooled {pz / meas:.3f} steps {steps / meas:.3f} skip {sk / meas:.3f}", flush=True)


def main():
    m = ResNet20(classes=CLASSES)
    m.load_state_dict(torch.load(CKPT, weights_only=True)["state_dict"]); m.eval()
    xtr, _ = load_cifar(True); xte, _ = load_cifar(False)
    g = torch.Generator().manual_seed(1)
    qn = QNet(m, xtr[torch.randperm(len(xtr), generator=g)[:500]])
    tabs = {d: low_tables(d) for d in DESIGNS}
    out = {}
    orig = QNet.conv

    def conv(self, name, x, acc, calibrate, stats):
        if not calibrate:
            L = self.layers[name]; xq, _ = self._qa(name, x, False)
            cols = F.unfold(xq.double(), 3, padding=1, stride=L.get("stride", 1)).long()
            w = L["wq"].flatten(1)
            p = (cols[:, :, None, :] * w.T[None, :, :, None])  # B,K,C,L
            analyse(name, p.permute(0, 2, 3, 1).reshape(-1, p.shape[1]), tabs, out)
            del p
        return orig(self, name, x, acc, calibrate, stats)
    QNet.conv = conv
    with torch.no_grad():
        qn.forward(xte[:24], None)
    summary = {}
    for d, rows in out.items():
        summary[d] = {k: {"median": float(np.median([r[k] for r in rows])),
                          "range": [float(min(r[k] for r in rows)), float(max(r[k] for r in rows))]}
                      for k in ("pooled", "steps", "skip")}
        print(d, json.dumps(summary[d]))
    json.dump({"summary": summary, "layers": out},
              open(f"cnn_state_diag_{os.environ.get('ACC_DATASET', 'cifar10')}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
