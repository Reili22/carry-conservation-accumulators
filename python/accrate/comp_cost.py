"""Area cost of clearing to the drift-compensation constant instead of zero (Section 6)."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import acc_designs  # noqa: E402
import asic_flow  # noqa: E402
from product_law import product_pmf  # noqa: E402
from theory import best_reset, low_tables, reset_mse  # noqa: E402

N = 144


def preload(design):
    """Best clear constant the register can hold (theory.best_reset), not -round(E E_N): rounding and
    truncation do not store the low bits, and a stored low part starts in state preload mod q."""
    k, z, c = low_tables(design)
    pmf = product_pmf(acc_designs.SIGNED).reshape(-1, 1 << k).sum(0)
    pre, mse = best_reset(z, c, N, pmf)
    return pre, mse


def main(designs=("round_4", "evo_add8u_6QU", "trunc_4")):
    base_rtl = acc_designs.rtl
    out = {}
    for d in designs:
        pre, mse = preload(d)
        top, text, extra = base_rtl(d)
        lo = int(re.search(r"reg \[23:(\d+)\] T;", text).group(1))
        pre -= pre % (1 << lo)  # the dropped low bits do not change the error (carry conservation)
        k, z, c = low_tables(d)
        pmf = product_pmf(acc_designs.SIGNED).reshape(-1, 1 << k).sum(0)
        assert abs(reset_mse(z, c, N, pre, pmf) - mse) < 1e-6 * mse, (d, pre)
        P = pre & acc_designs.MASK
        const = f"{24 - lo}'d{P >> lo}"
        assert (P >> lo) << lo == P
        text_c = text.replace(f"module {top}(", f"module {top}_pre(").replace("clr ? 0 :", f"clr ? {const} :")
        asic_flow.rtl = lambda name, t=text_c, e=extra, tp=top: (f"{tp}_pre", t, e)
        syn = asic_flow.synth(d)
        asic_flow.rtl = base_rtl
        zero = asic_flow.synth(d)
        a0 = min(m["area_um2"] for m in zero["maps"].values())
        a1 = min(m["area_um2"] for m in syn["maps"].values())
        out[d] = {"preload": pre, "mse_reset": mse, "area_zero": a0, "area_const": a1, "delta": a1 - a0}
        print(d, out[d])
    Path(__file__).with_name("comp_cost.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
