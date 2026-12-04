"""Revision (reviewer 3, minor 2): cost of a programmable clear value for the CIFAR-100 designs.

Table 4 reports zero-clear signed blocks, while the convolution runs clear each layer to its own
preset.  A shared MAC needs the clear value as an input (from a configuration register).  This script
synthesizes each design with `clr ? pre[W-1:lo] : ...` (pre a W-bit input port) and with the zero clear,
best of the 18 mappings, signed operands.  Writes preset_cost.json.
"""
import json
import os
import re
from pathlib import Path

os.environ["ACC_SIGNED"] = "1"
import acc_designs  # noqa: E402
import asic_flow  # noqa: E402

DESIGNS = ("exact", "round_5", "round_6", "round_7", "round_8", "trunc_4", "trunc_6", "trunc_7",
           "evo_add8u_0E2", "evo_add8u_6QU", "evo_add8u_2LL", "loa_5")


def main():
    assert acc_designs.SIGNED
    base_rtl = acc_designs.rtl
    W = acc_designs.W
    out = {}
    for d in DESIGNS:
        top, text, extra = base_rtl(d)
        m = re.search(r"reg \[%d:(\d+)\] T;" % (W - 1), text)
        lo = int(m.group(1))
        sl = f"pre[{W - 1}:{lo}]" if lo else "pre"
        prog = (text.replace(f"module {top}(", f"module {top}_prog(")
                    .replace("input clr,", f"input clr, input [{W - 1}:0] pre,")
                    .replace("clr ? 0 :", f"clr ? {sl} :"))
        assert prog.count(f"clr ? {sl} :") == 1, d
        asic_flow.rtl = lambda name, t=prog, e=extra, tp=top: (f"{tp}_prog", t, e)
        p = asic_flow.synth(d)
        asic_flow.rtl = base_rtl
        z = asic_flow.synth(d)
        a0 = min(x["area_um2"] for x in z["maps"].values())
        a1 = min(x["area_um2"] for x in p["maps"].values())
        out[d] = {"area_zero": a0, "area_prog": a1, "delta": a1 - a0}
        print(d, out[d], flush=True)
    Path(__file__).with_name("preset_cost.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
