import csv, json
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent
E = here.parent / "results"
BR = here.parent / "bridge/results"
PUE, EU = 1.3, 0.258


def idle(run_dir, fallback=None):
    d = {int(p.stem[3:]): json.loads(p.read_text())["idle_w"] for p in (run_dir / "idle").glob("gpu*.json")}
    return d or (fallback or {})


rows = []
for label, rd, idl in (("oct_mixed", E / "main", idle(E / "main")), ("oct_sorted", E / "bucketed", idle(E / "bucketed", idle(E / "main"))),
                       ("bridge_mixed", BR / "bridge", idle(BR / "bridge")), ("bridge_sorted", BR / "bridge_sorted", idle(BR / "bridge"))):
    for f in sorted((rd / "energy").glob("*.jsonl")):
        reps = {}
        for l in f.open():
            r = json.loads(l); reps.setdefault((r["workload"], r["batch"]), []).append(r)
        for (w, b), rs in reps.items():
            gross = np.array([r["joules_counter"] / r["n"] for r in rs])
            net = np.array([(r["joules_counter"] - idl[r["gpu"]] * r["seconds"]) / r["n"] for r in rs])
            rows.append({"run": label, "system": f.stem, "workload": w, "batch": b, "reps": len(rs), "gross_mean": gross.mean(),
                         "net_mean": net.mean(), "net_median": float(np.median(net)), "cv_gross": gross.std(ddof=1) / gross.mean(),
                         "median_vs_mean_pct": 100 * (np.median(net) / net.mean() - 1), "idle_share_pct": 100 * (1 - net.mean() / gross.mean())})
with (here / "recomputed/gross_median.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
oct_ = [r for r in rows if r["run"].startswith("oct")]
d = np.array([r["median_vs_mean_pct"] for r in oct_])
m = max(oct_, key=lambda r: abs(r["median_vs_mean_pct"]))
print(f"19 Oct: {len(oct_)} configs; |median-mean| < 2%: {np.mean(np.abs(d) < 2):.3f}; max {abs(m['median_vs_mean_pct']):.2f}% ({m['system']} {m['workload']} b{m['batch']} {m['run']})")
br = [r for r in rows if r["run"].startswith("bridge")]
print(f"bridge: {len(br)} configs; counter-energy CV median {np.median([r['cv_gross'] for r in br]):.4f}, max {max(r['cv_gross'] for r in br):.4f}")
sel = {}
for r in oct_:
    if r["workload"] == "main" and r["batch"] == 32 and (r["run"] == "oct_sorted" or r["system"] not in sel):
        sel[r["system"]] = r
for s, r in sel.items():
    print(f"{s:18s} {r['run']:10s} net {r['net_mean']:8.2f}  gross {r['gross_mean']:8.2f}  idle share {r['idle_share_pct']:5.1f}%  "
          f"gross kWh/M {r['gross_mean'] / 3.6 * PUE:7.2f}  EU kg {r['gross_mean'] / 3.6 * PUE * EU:6.2f}")
