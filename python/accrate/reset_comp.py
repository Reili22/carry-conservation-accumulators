"""Finite-length MSE under reset compensation (reviewer Major 1).

mse_comp_<n>[_prod] (theory.py, product_law.py) assumes an additive output
correction b_n = round(E S_n).  In hardware the constant is loaded at clear, so
the register starts in low state x0 = pre mod q and rounding/truncation drop the
low bits of pre.  Adds to hw_study_{u,s}.json, for n = 144, 576 under the uniform
and the product-residue law:
  mse_naive_<n>[_prod]  clear to pre = -round(E S_n from x0 = 0)  (rule of the released RTL,
                         comp_cost.py, the CNN runs and the FIR study)
  mse_reset_<n>[_prod]  clear to the best constant the register can hold (theory.best_reset)
  preset_<n>[_prod]     that constant
"""
import json
from pathlib import Path

from product_law import product_pmf
from theory import best_reset, low_tables, moments, reset_mse

HERE = Path(__file__).parent
NS = (144, 576)


def law_fields(design, pmf, sfx):
    k, z, c = low_tables(design)
    q = 1 << k
    if q == 1:
        return {f"{m}_{n}{sfx}": 0 for n in NS for m in ("mse_naive", "mse_reset", "preset")}
    p = None if pmf is None else pmf.reshape(-1, q).sum(0)
    out = {}
    for n in NS:
        mean, _ = moments(z, c, [n], pmf=p)[n]
        out[f"mse_naive_{n}{sfx}"] = reset_mse(z, c, n, int(-round(mean)), p)
        out[f"preset_{n}{sfx}"], out[f"mse_reset_{n}{sfx}"] = best_reset(z, c, n, p)
    return out


def main():
    uni = {}
    for tag, signed in (("u", False), ("s", True)):
        p = HERE / f"hw_study_{tag}.json"
        rows = json.loads(p.read_text())
        pmf = product_pmf(signed)
        for r in rows:
            d = r["design"]
            if d not in uni:
                uni[d] = law_fields(d, None, "")
            r.update(uni[d])
            r.update(law_fields(d, pmf, "_prod"))
            print(tag, d, {k: round(v, 2) for k, v in r.items() if k.startswith(("mse_comp_144", "mse_naive_144",
                                                                             "mse_reset_144"))}, flush=True)
        p.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
