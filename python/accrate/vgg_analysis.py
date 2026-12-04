"""Second architecture (reviewer 1): VGG-8 on CIFAR-10 with data-calibrated compensation (vgg_cal.jsonl).

Same criteria as the ResNet-20 study (analyze_cnn.py): best signed synthesized area, the one-point
margin against exact INT8 accuracy, and agreement with the quantizer twins of Theorems 1 and 2.
"""
import json
from pathlib import Path

import numpy as np

from analyze_cnn import TWINS, TWINS_CAL, hw_best, load
from theory import metrics

HERE = Path(__file__).parent


def main():
    vgg, res = load("vgg_cal.jsonl"), load("cnn_cal.jsonl")
    hw = hw_best("s")
    ex = vgg["exact"]["top1"]
    rows = []
    for d, r in vgg.items():
        if d == "int8_exact_ref":
            continue
        m = metrics(d)
        rows.append({"design": d, "reference": d == "exact" or d.startswith(("round_", "trunc_")),
                     "state_blind": m["state_blind"], "top1": r["top1"], "delta": r["top1"] - ex,
                     "resnet_top1": res.get(d, {}).get("top1"), "area_um2": hw[d]["area_um2"]})
    within = sorted((x for x in rows if x["delta"] >= -0.01), key=lambda x: x["area_um2"])
    cheapest = within[0]
    apx_within = [x for x in within if not x["reference"]]
    out_band = sorted(x["design"] for x in rows if x["delta"] < -0.01)
    agree = []
    for d, t in {**TWINS, **TWINS_CAL}.items():
        if d in vgg and t in vgg:
            a, b = np.array(vgg[d]["preds"]), np.array(vgg[t]["preds"])
            agree.append({"design": d, "twin": t, "agree": float(np.mean(a == b))})
    # rank agreement with ResNet-20 (calibrated top-1)
    both = [x for x in rows if x["resnet_top1"] is not None]
    rx = np.argsort(np.argsort([x["top1"] for x in both]))
    ry = np.argsort(np.argsort([x["resnet_top1"] for x in both]))
    summary = {
        "float_top1": vgg["exact"]["float_top1"], "exact_int8_top1": ex, "n": vgg["exact"]["n"],
        "cheapest_within_one_point": cheapest["design"], "cheapest_area_um2": cheapest["area_um2"],
        "cheapest_approximate_within_one_point": apx_within[0]["design"] if apx_within else None,
        "cheapest_approximate_area_um2": apx_within[0]["area_um2"] if apx_within else None,
        "outside_one_point": out_band,
        "area_saving_vs_exact": 1 - cheapest["area_um2"] / hw["exact"]["area_um2"],
        "twin_agreement_min": min(a["agree"] for a in agree), "twin_agreement_max": max(a["agree"] for a in agree),
        "spearman_top1_vs_resnet": float(np.corrcoef(rx, ry)[0, 1]),
    }
    print(json.dumps(summary, indent=1))
    for x in sorted(rows, key=lambda x: x["area_um2"]):
        print(f"{x['design']:16s} {x['area_um2']:7.1f} {100 * x['top1']:6.1f} {100 * x['delta']:+6.1f}"
              f"  ResNet-20 {100 * (x['resnet_top1'] or 0):5.1f}")
    for a in agree:
        print(f"twin {a['design']:15s} vs {a['twin']:8s} agree {a['agree']:.3f}")
    (HERE / "vgg_analysis.json").write_text(json.dumps({"summary": summary, "rows": rows, "twins": agree},
                                                       indent=1))
    # supplementary table: every design by area, VGG-8 and ResNet-20 calibrated top-1
    lines = [r"\begin{longtable}{lrrr}",
             r"\caption{Calibrated top-1 accuracy (\%) of VGG-8 and ResNet-20 on the same 1000 CIFAR-10 test "
             r"images, with best signed synthesized area ($\mu$m$^2$). Designs are sorted by area.}"
             r"\label{tab:vgg}\\", r"\toprule", r"Design & Area & VGG-8 & ResNet-20 \\", r"\midrule", r"\endfirsthead",
             r"\caption[]{(continued)}\\", r"\toprule", r"Design & Area & VGG-8 & ResNet-20 \\", r"\midrule",
             r"\endhead"]
    for x in sorted(rows, key=lambda x: (x["area_um2"], x["design"])):
        d = x["design"].replace("evo_", "").replace("_", r"\_")
        lines.append(f"\\texttt{{{d}}} & {x['area_um2']:.1f} & {100 * x['top1']:.1f} & "
                     f"{100 * x['resnet_top1']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    out = HERE.parents[1] / "paper" / "integration_carry" / "vgg_table.tex"
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
