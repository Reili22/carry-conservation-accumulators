"""Technology-node check (reviewer 1): the post-route comparison repeated in ASAP7 (7 nm predictive PDK).

Same flow, trace, gate-level simulation and analysis as pnr_flow.py / pnr_analysis.py; only the
platform changes (ORFS asap7, RVT cells, default BC corner, periods in ps).  One relaxed clock
(500 ps, met by every design without timing repair) and the same four implementation
configurations; the cost of a design is again its best routed result.

Designs: every reference (exact, round_t, trunc_t, tplus_t), and per variant 20 approximate
designs: all designs that were cheaper than their reference in either Nangate45 metric (the
candidates most likely to change sides), the CNN equivalence set (signed), and the rest chosen
at evenly spaced quantiles of the Nangate45 post-route area penalty.  Pruned netlists of the
selected state-blind designs are routed as twin implementations, as in pnr_flow.py.

  python pnr_asap7.py libs | prepare | run [-j N] | sim | power | collect | analyse | table
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import pnr_flow as pf

HERE = Path(__file__).resolve().parent
PNR = Path(os.environ.get("ACC_PNR7_DIR", r"C:/accrate_asap7"))
PERIOD_PS = 500
N_APX = 20
CNN_SET = ("evo_add8u_0E2", "evo_add8u_6QU", "evo_add8u_2LL", "loa_5")

CONFIG = """export DESIGN_NAME = {top}
export DESIGN_NICKNAME = {nick}
export PLATFORM = asap7
export VERILOG_FILES = {src}
export SDC_FILE = {sdc}
export CORE_UTILIZATION = 50
export PLACE_DENSITY_LB_ADDON = 0.20
export TNS_END_PERCENT = 100
export GPL_PLACE_IOS = 1
export SYNTH_REPEATABLE_BUILD = 1
export DONT_BUFFER_PORTS = 1
"""

RUN_ONE = pf.RUN_ONE.replace("results/nangate45/", "results/asap7/")
# the flow's LIB_FILES (RVT, BC corner = FF), decompressed once into PNR/lib7 by libs()
LIB7 = ("asap7sc7p5t_AO_RVT_FF_nldm_211120.lib.gz", "asap7sc7p5t_INVBUF_RVT_FF_nldm_220122.lib.gz",
        "asap7sc7p5t_OA_RVT_FF_nldm_211120.lib.gz", "asap7sc7p5t_SIMPLE_RVT_FF_nldm_211120.lib.gz",
        "asap7sc7p5t_SEQ_RVT_FF_nldm_220123.lib")
_READ_LIBS = "foreach f [lsort [glob /work/pnr/lib7/*.lib]] { read_liberty $f }"
METRICS = (pf.METRICS
           .replace("read_liberty /OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib",
                    _READ_LIBS)
           .replace("[string match FILLCELL* $nm] || [string match TAPCELL* $nm]",
                    "[string match FILLER* $nm] || [string match TAPCELL* $nm] || [string match DECAP* $nm]")
           .replace("[string match DFF* $nm]", "[string match DFF* $nm]")
           .replace("[string match BUF* $nm] || [string match CLKBUF* $nm]",
                    "[string match BUF* $nm] || [string match HB*BUF* $nm]"))
POWER = pf.POWER.replace(
    "read_liberty /OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib", _READ_LIBS)


def _setup():
    """Point pnr_flow at the ASAP7 work area and scripts (its docker/sim helpers use these globals)."""
    pf.PNR, pf.CONFIG, pf.RUN_ONE, pf.METRICS, pf.POWER = PNR, CONFIG, RUN_ONE, METRICS, POWER
    pf.CLOCKS = {"relax": PERIOD_PS / 1000}


def selection(var):
    a = json.loads((HERE / "pnr_analysis.json").read_text())
    neg = set()
    for clock in ("relax", "tight"):
        for m in ("diffusion", "diffusion_prod", "mse_comp_144", "mse_comp_144_prod"):
            for d in a[f"best/{var}/{clock}/{m}"]["designs"]:
                if d.get("area", 1) < 0 or d.get("energy", 1) < 0:
                    neg.add(d["design"])
    if var == "s":
        neg |= set(CNN_SET)
    rest = sorted((d["area"], d["design"]) for d in a[f"best/{var}/relax/diffusion_prod"]["designs"]
                  if "area" in d and d["design"] not in neg)
    m = N_APX - len(neg)
    idx = np.unique(np.round(np.linspace(0, len(rest) - 1, m)).astype(int))
    return sorted(neg) + [rest[i][1] for i in idx]


def prepare_variant(signed):
    os.environ["ACC_SIGNED"] = "1" if signed else "0"
    sys.path.insert(0, str(HERE))
    import acc_designs
    assert acc_designs.SIGNED == signed
    var = "s" if signed else "u"
    theory = {r["design"]: r for r in json.loads((HERE / f"hw_study_{var}.json").read_text())}
    apx = selection(var)
    refs = [d for d in pf.designs() if d.startswith(("exact", "round_", "trunc_", "tplus_"))]
    srcs = []
    for d in refs + apx:
        top, text, extra = acc_designs.rtl(d)
        srcs.append((d, top, text + "".join("\n" + Path(p).read_text() for p in extra)))
    for d in apx:
        if theory[d]["state_blind"]:
            top, text, extra = pf.pruned_rtl(acc_designs, d)
            srcs.append((f"prune_{d}", top, text + "".join("\n" + Path(p).read_text() for p in extra)))
    jobs = []
    for d, top, src in srcs:
        for cfg in pf.CFGS:
            job = PNR / var / ("relax" + (f"-{cfg}" if cfg else "")) / d
            if (job / "status").exists():
                continue
            job.mkdir(parents=True, exist_ok=True)
            (job / "acc.v").write_text(src)
            (job / "constraint.sdc").write_text(pf.SDC.format(top=top, period=PERIOD_PS))
            conf = CONFIG.format(top=top, nick=f"{var}_{job.parent.name}_{d}", src=pf._wpath(job / "acc.v"),
                                 sdc=pf._wpath(job / "constraint.sdc"))
            lines = [ln for ln in conf.splitlines() if not any(ln.startswith(f"export {k} ") for k in pf.CFGS[cfg])]
            lines += [f"export {k} = {v}" for k, v in pf.CFGS[cfg].items()]
            (job / "config.mk").write_text("\n".join(lines) + "\n")
            (job / "meta.json").write_text(json.dumps({"design": d, "top": top, "variant": var, "clock": "relax",
                                                       "cfg": cfg, "period_ns": PERIOD_PS / 1000,
                                                       "platform": "asap7"}))
            jobs.append(job)
    sel = json.dumps({"approximate": apx, "references": refs}, indent=1)
    (PNR / f"selection_{var}.json").write_text(sel)
    (HERE / f"asap7_selection_{var}.json").write_text(sel)
    return jobs


def libs():
    (PNR / "lib7").mkdir(parents=True, exist_ok=True)
    src = "/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM"
    cmd = "; ".join((f"zcat {src}/{f} > /work/pnr/lib7/{f[:-3]}" if f.endswith(".gz") else
                     f"cp {src}/{f} /work/pnr/lib7/{f}") for f in LIB7)
    r = pf._docker(cmd)
    assert r.returncode == 0, r.stderr


def models():
    """Verilog behavioural models of every ASAP7 cell (from the flow's liberty files)."""
    out = PNR / "asap7_models.v"
    libs = sorted((PNR / "lib7").glob("*.lib"))
    texts = []
    for lib in libs:
        pf.LIB = lib
        tmp = PNR / "_m.v"
        pf.cell_models(tmp)
        texts.append(tmp.read_text().replace("`timescale 1ps/1ps\n", ""))
    seen, mods = set(), []
    for t in texts:
        for m in t.split("module ")[1:]:
            name = m.split("(", 1)[0].strip()
            if name not in seen:
                seen.add(name)
                mods.append("module " + m)
    out.write_text("`timescale 1ps/1ps\n" + "".join(mods))
    return out


def sim(j=16):
    _setup()
    m = models()
    for var in ("u", "s"):
        subprocess.run([sys.executable, __file__, "_sim", var, str(j), str(m)], check=True,
                       env=dict(os.environ, ACC_SIGNED="1" if var == "s" else "0"))


def _sim_variant(var, j, m):
    from concurrent.futures import ThreadPoolExecutor
    jobs = [p for p in pf._jobs() if p.parts[-3] == var and (p / "status").exists()
            and (p / "status").read_text().strip() == "ok"]
    bad = []
    with ThreadPoolExecutor(max_workers=j) as ex:
        for job, err in ex.map(lambda p: pf.sim_job(p, Path(m)), jobs):
            if err:
                bad.append((str(job), err))
    print(f"{var}: {len(jobs)} routed jobs, simulation failures: {len(bad)}")
    for b in bad[:20]:
        print(b)


def collect():
    _setup()
    rows = []
    for job in pf._jobs():
        meta = json.loads((job / "meta.json").read_text())
        st = (job / "status").read_text().strip() if (job / "status").exists() else "missing"
        r = dict(meta, status=st, sim_ok=(job / "sim_ok").exists())
        if (job / "metrics.log").exists():
            for k, v in pf.re.findall(r"^METRIC (\S+) (\S+)", (job / "metrics.log").read_text(), pf.re.M):
                r[k] = float(v)
            if "wns_ns" in r:  # ASAP7 libraries are in ps
                r["wns_ps"], r["wns_ns"] = r["wns_ns"], r["wns_ns"] / 1000
                r["whs_ps"], r["whs_ns"] = r["whs_ns"], r["whs_ns"] / 1000
        if (job / "power.log").exists():
            p = pf._power_total((job / "power.log").read_text())
            if p:
                r.update(p)
                r["energy_fJ_per_op"] = p["total_W"] * meta["period_ns"] * 1e-9 * 1e15
        rows.append(r)
    (HERE / "pnr_asap7_study.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} runs, {sum(r['status'] == 'ok' for r in rows)} routed, "
          f"{sum(r['sim_ok'] for r in rows)} simulated, {sum('total_W' in r for r in rows)} with power")


def analyse():
    """pnr_analysis.analyse on the ASAP7 runs, restricted to the selected designs; Nangate45 alongside."""
    import pnr_analysis as pa
    runs = {}
    for r in json.loads((HERE / "pnr_asap7_study.json").read_text()):
        runs.setdefault((r["variant"], r["clock"], r["design"]), []).append(r)
    nangate = json.loads((HERE / "pnr_analysis.json").read_text())
    report = {}
    for var in ("u", "s"):
        sel = set(json.loads((HERE / f"asap7_selection_{var}.json").read_text())["approximate"])
        theory = json.loads((HERE / f"hw_study_{var}.json").read_text())
        for metric in ("diffusion", "diffusion_prod", "mse_comp_144", "mse_comp_144_prod",
                       "mse_comp_576", "mse_comp_576_prod"):
            res = [x for x in pa.analyse(theory, runs, var, "relax", metric) if x["design"] in sel]
            ng = {x["design"]: x for x in nangate[f"best/{var}/relax/{metric}"]["designs"]}
            for x in res:
                x["nangate_area"], x["nangate_energy"] = ng[x["design"]].get("area"), ng[x["design"]].get("energy")
            a = np.array([x["area"] for x in res if "area" in x])
            e = np.array([x["energy"] for x in res if "energy" in x])
            an = np.array([x["nangate_area"] for x in res if "area" in x and x["nangate_area"] is not None])
            en = np.array([x["nangate_energy"] for x in res if "energy" in x and x["nangate_energy"] is not None])
            s = {"n": len(res), "n_area": len(a), "n_energy": len(e),
                 "area_med": float(np.median(a)), "area_min": float(a.min()),
                 "energy_med": float(np.median(e)), "energy_min": float(e.min()),
                 "nangate_area_med": float(np.median(an)), "nangate_energy_med": float(np.median(en)),
                 "cheaper_area": [x["design"] for x in res if x.get("area", 1) < 0],
                 "cheaper_energy": [x["design"] for x in res if x.get("energy", 1) < 0],
                 "cheaper_both": [x["design"] for x in res if x.get("area", 1) < 0 and x.get("energy", 1) < 0],
                 "spearman_area": float(_spearman([x["area"] for x in res if "area" in x and x["nangate_area"] is not None],
                                                  list(an)))}
            report[f"{var}/{metric}"] = {"summary": s, "designs": res}
            print(f"[{var} {metric:18s}] n={s['n']} area med {100*s['area_med']:+.1f}% (Nangate45 "
                  f"{100*s['nangate_area_med']:+.1f}%) min {100*s['area_min']:+.1f}% | energy med "
                  f"{100*s['energy_med']:+.1f}% (Nangate45 {100*s['nangate_energy_med']:+.1f}%) min "
                  f"{100*s['energy_min']:+.1f}% | both<0 {s['cheaper_both']} | rho_area {s['spearman_area']:.2f}")
    (HERE / "pnr_asap7_analysis.json").write_text(json.dumps(report, indent=1, default=float))


def table(out=HERE.parents[1] / "paper" / "integration_carry" / "asap7_table.tex"):
    """Supplementary table: per-design post-route penalties (product law, diffusion), ASAP7 vs Nangate45."""
    a = json.loads((HERE / "pnr_asap7_analysis.json").read_text())
    pct = lambda v: "--" if v is None else f"${100 * v:+.1f}$"  # noqa: E731
    lines = [r"\begin{longtable}{llcrrrr}",
             r"\caption{Post-route penalties against the cheapest reference with no larger diffusion under the "
             r"product-residue law: ASAP7 (500~ps) and Nangate45 (1.5~ns), best of four configurations. "
             r"Negative values are savings.}\label{tab:asap7}\\",
             r"\toprule", r"Operands & Design & Carry & \multicolumn{2}{c}{ASAP7 (\%)} & "
             r"\multicolumn{2}{c}{Nangate45 (\%)} \\", r" & & & Area & Energy & Area & Energy \\", r"\midrule",
             r"\endfirsthead", r"\caption[]{(continued)}\\", r"\toprule",
             r"Operands & Design & Carry & \multicolumn{2}{c}{ASAP7 (\%)} & \multicolumn{2}{c}{Nangate45 (\%)} \\",
             r" & & & Area & Energy & Area & Energy \\", r"\midrule", r"\endhead"]
    for var, name in (("u", "Unsigned"), ("s", "Signed")):
        for x in sorted(a[f"{var}/diffusion_prod"]["designs"], key=lambda x: x["design"]):
            d = x["design"].replace("evo_", "").replace("_", r"\_")
            lines.append(f"{name} & \\texttt{{{d}}} & {'blind' if x['blind'] else 'aware'} & {pct(x.get('area'))} & "
                         f"{pct(x.get('energy'))} & {pct(x['nangate_area'])} & {pct(x['nangate_energy'])} \\\\")
        s = a[f"{var}/diffusion_prod"]["summary"]
        lines.append(f"\\multicolumn{{3}}{{l}}{{{name}, median}} & {pct(s['area_med'])} & {pct(s['energy_med'])} & "
                     f"{pct(s['nangate_area_med'])} & {pct(s['nangate_energy_med'])} \\\\")
        lines.append(r"\midrule" if var == "u" else r"\bottomrule")
    lines.append(r"\end{longtable}")
    Path(out).write_text("\n".join(lines) + "\n")
    print("wrote", out)


def _spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return np.corrcoef(rx, ry)[0, 1]


if __name__ == "__main__":
    _setup()
    cmd = sys.argv[1]
    if cmd == "prepare":
        n = 0
        for s in (False, True):
            n += len(subprocess.run([sys.executable, __file__, "_prep", str(int(s))], check=True,
                                    capture_output=True, text=True).stdout.split())
        print(f"{n} jobs")
    elif cmd == "_prep":
        print(" ".join(p.name for p in prepare_variant(sys.argv[2] == "1")))
    elif cmd == "libs":
        libs()
    elif cmd == "run":
        j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 8
        sel = [Path(a) for a in sys.argv[2:] if not a.startswith("-") and not a.isdigit()]
        pf.run(sel or None, j=j)
    elif cmd == "sim":
        sim()
    elif cmd == "_sim":
        _sim_variant(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif cmd == "power":
        pf.power()
    elif cmd == "collect":
        collect()
    elif cmd == "analyse":
        analyse()
    elif cmd == "table":
        table()
