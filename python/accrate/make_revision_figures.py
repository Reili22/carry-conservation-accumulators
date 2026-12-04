"""Revised Figs. 2, 5 and 6 (reviewer 2, comment 4).  Same data as make_submission_figures.py and
make_figures.cnn_figure; written to paper/integration_carry/figures/revised/ for review before replacing.

Changes: legends above the panels, the bounded low-register term of Lemma 1 drawn and labelled (Fig. 2);
reference line, 'cheaper' region, n and count below zero per flow, and panel letters (Fig. 5);
exact-INT8 line, one-point margin band, labels of the cheapest equivalent designs and a shared
legend (Fig. 6).  All text >= 7 pt at the printed width.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import make_figures as mf  # noqa: E402
from make_figures import (AWARE, BLUE_DARK, CORAL, CORAL_DARK, MINT, MINT_DARK, ROSE_DARK, YELLOW,  # noqa: E402
                          YELLOW_DARK, finish_axes)
from make_submission_figures import _cost_data  # noqa: E402
from acc_designs import CLASSIC, step_fn  # noqa: E402

OUT = mf.FIG / "revised"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "legend.fontsize": 7.5, "axes.titlesize": 8.5})
GREY = "#5C6670"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def carry_identity_figure():
    rng = np.random.default_rng(23)
    operands = rng.integers(0, 256, size=96, dtype=np.int64)
    designs = (("loawa_4", "(a) LOAWA, $k=4$: state-blind carry"),
               ("loa_4", "(b) LOA, $k=4$: state-aware carry"),
               ("ama5_4", "(c) AMA5, $k=4$: delayed carry"))
    fig, axes = plt.subplots(3, 1, figsize=(6.8, 4.9), sharex=True)
    for ax, (name, title) in zip(axes, designs):
        kind, _, width = name.partition("_")
        k = int(width); q = 1 << k
        low, step = CLASSIC[kind][1], step_fn(name)
        state = np.array([0], dtype=np.int64)
        actual, carry_only = [0], [0]
        total = carry = 0
        for u in operands:
            x, r = int(state[0] % q), int(u % q)
            _, c = low(np.array([x]), np.array([r]), k)
            carry += q * int(c[0]) - r
            state = step(state, np.array([u], dtype=np.int64))
            total += int(u)
            actual.append(int(state[0]) - total)
            carry_only.append(carry)
            assert actual[-1] - carry == int(state[0] % q)  # Lemma 1: the difference is the low state
        n = np.arange(len(actual)); a, cs = np.array(actual), np.array(carry_only)
        ax.fill_between(n, cs, cs + q - 1, color=YELLOW, alpha=0.45, lw=0,
                        label=rf"bound of Lemma 1: $\sum(qC_i-R_i)\leq E_n<\sum(qC_i-R_i)+q$")
        ax.plot(n, cs, "-", color=YELLOW_DARK, lw=1.0, label=r"carry term $\sum_{i\leq n}(qC_i-R_i)$")
        ax.plot(n, a, "-", color=BLUE_DARK, lw=1.4, label=r"measured error $E_n$")
        gap = a - cs
        ax.text(0.01, 0.06 if name == "loawa_4" else 0.95,
                f"$E_n-\\sum(qC_i-R_i)=X_n\\in[{gap.min()},{gap.max()}]$, $q={q}$",
                transform=ax.transAxes, ha="left", va="bottom" if name == "loawa_4" else "top",
                fontsize=7, color=GREY)
        ax.set_title(title, loc="left")
        ax.set_ylabel("error (LSB)")
        finish_axes(ax)
    axes[2].set_xlabel("number of accumulations $n$ (uniform 8-bit operands)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), handlelength=1.6)
    fig.tight_layout(h_pad=0.5, rect=(0, 0, 1, 0.95))
    save(fig, "carry_identity")


def cost_distribution_figure():
    rows = _cost_data()
    rng = np.random.default_rng(2026)
    colors = [BLUE_DARK, MINT_DARK, CORAL_DARK, YELLOW_DARK]
    labels = ["ASIC synthesis\n(best of 18 mappings)", "post-route\n1.5 ns", "post-route\n0.55 ns",
              "FPGA (KV260)\nLUTs"]
    fig, axes = plt.subplots(2, 1, figsize=(6.9, 5.0), sharex=True)
    metrics = (("area", "(a) area overhead (%)\n[LUT overhead on FPGA]"),
               ("energy", "(b) energy overhead (%)"))
    for ax, (metric, ylabel) in zip(axes, metrics):
        ax.axhspan(-12, 0, color=MINT, alpha=0.35, lw=0)
        ax.axhline(0, color=ROSE_DARK, lw=0.9, ls="--")
        ax.text(0.55, -1.5, "below 0: cheaper than every equally accurate reference", ha="left",
                va="top", fontsize=7, color=GREY)
        for pos, (flow, color) in enumerate(zip(rows, colors), start=1):
            if flow == "FPGA LUT" and metric == "energy":
                ax.text(pos, 30, "energy not\nmeasured\non FPGA", ha="center", va="center", fontsize=7,
                        color=GREY, style="italic")
                continue
            if flow == "FPGA LUT":
                v = np.array([100 * (r["lut"] / r["lut_ref"] - 1) for r in rows[flow] if r["lut_ref"]], float)
            else:
                v = np.array([100 * r[metric] for r in rows[flow] if isinstance(r.get(metric), (int, float))])
            ax.scatter(pos + rng.uniform(-0.19, 0.19, len(v)), v, s=7, color=color, alpha=0.35,
                       edgecolors="none", zorder=2)
            ax.boxplot([v], positions=[pos], widths=0.38, showfliers=False, patch_artist=True,
                       boxprops={"facecolor": "none", "edgecolor": color, "linewidth": 1.0},
                       medianprops={"color": "#26323C", "linewidth": 1.4},
                       whiskerprops={"color": color, "linewidth": 0.8}, capprops={"color": color, "linewidth": 0.8})
            ax.text(pos, 64, f"median {np.median(v):.1f}%\n$n$={len(v)}, {int((v < 0).sum())} below 0",
                    ha="center", va="bottom", fontsize=7, color=color)
        ax.set_ylabel(ylabel)
        ax.set_ylim(-12, 78); ax.set_xlim(0.5, 4.5)
        finish_axes(ax)
    axes[1].set_xticks(range(1, 5), labels)
    fig.suptitle("Overhead of each approximate design over the cheapest exact reference with no larger "
                 "diffusion (product-residue law)", fontsize=8, y=0.995)
    fig.tight_layout(h_pad=0.6)
    save(fig, "cost_distribution")


def cnn_figure():
    tab = json.loads((mf.DATA / "cnn_analysis.json").read_text())["table"]
    ex = next(r for r in tab if r["design"] == "exact")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))
    for ax, key, title in zip(axes, ("raw", "calibrated"),
                              ("(a) no compensation", "(b) data-calibrated compensation")):
        e = 100 * ex[key]
        ax.axhline(e, color=CORAL_DARK, lw=0.8, ls=":")
        ax.axhspan(e - 1, e, color=CORAL, alpha=0.18, lw=0)
        for fam, col, ls in (("round_", YELLOW_DARK, "-"), ("trunc_", MINT_DARK, "--")):
            R = sorted([r for r in tab if r["design"].startswith(fam) and r[key] == r[key]], key=lambda r: r["area_um2"])
            ax.plot([r["area_um2"] for r in R], [100 * r[key] for r in R], ls, color=col, marker="o", ms=3.5,
                    lw=1.2, markerfacecolor=YELLOW if fam == "round_" else MINT, markeredgecolor=col,
                    markeredgewidth=0.6, label="rounding $t$ (exact accumulation)" if fam == "round_"
                    else "truncation $t$ (exact accumulation)")
        for r in tab:
            if r["design"].startswith(("round_", "trunc_", "exact")) or r[key] != r[key]:
                continue
            blind = r["state_blind"]
            ax.scatter(r["area_um2"], 100 * r[key], s=20, facecolors="none" if blind else AWARE,
                       edgecolors=BLUE_DARK if blind else ROSE_DARK, linewidths=0.8, zorder=3)
        ax.scatter(ex["area_um2"], e, marker="*", s=60, color=CORAL, edgecolors=CORAL_DARK, linewidths=0.7,
                   zorder=4, label="exact INT8")
        ax.set_title(title, loc="left")
        ax.set_xlabel(r"best synthesized accumulator area ($\mu$m$^2$)")
        finish_axes(ax)
    axes[0].set_ylabel("top-1 accuracy (%), CIFAR-10")
    for r in tab:  # the large drops in (a)
        if r["raw"] == r["raw"] and r["raw"] < 0.85:
            axes[0].annotate(r["design"].replace("evo_", ""), (r["area_um2"], 100 * r["raw"]), xytext=(4, 0),
                             textcoords="offset points", fontsize=7, va="center", color=GREY)
    ax = axes[1]
    ax.set_ylim(89.8, 93.4)
    e = 100 * ex["calibrated"]
    ax.text(207, e - 0.75, "within 1 point of exact", fontsize=7, color=CORAL_DARK, ha="center", va="center")
    r8 = next(r for r in tab if r["design"] == "round_8")
    ax.annotate("round_8: cheapest\nwithin 1 point", (r8["area_um2"], 100 * r8["calibrated"]), xytext=(186, 90.45),
                textcoords="data", fontsize=7, arrowprops={"arrowstyle": "-", "lw": 0.5, "color": GREY})
    ax.annotate("trunc_8 (37.9%) below scale", xy=(0.02, 0.03), xycoords="axes fraction", fontsize=7, color=GREY)
    axes[1].scatter([], [], s=20, facecolors="none", edgecolors=BLUE_DARK, label="state-blind approximate")
    axes[1].scatter([], [], s=20, color=AWARE, edgecolors=ROSE_DARK, label="state-aware approximate")
    h0, l0 = axes[0].get_legend_handles_labels(); h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0 + h1[-2:], l0 + l1[-2:], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07),
               handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(w_pad=1.0)
    save(fig, "cnn_accuracy")


if __name__ == "__main__":
    carry_identity_figure()
    cost_distribution_figure()
    cnn_figure()
    print("revised figures in", OUT)
