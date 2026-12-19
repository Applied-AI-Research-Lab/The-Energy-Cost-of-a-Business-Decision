from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .config import RESULTS_ROOT
from .utils import read_jsonl

PAIRS = [("hf_gemma31b", "gemma_readout", "Gemma-4-31B readout"),
         ("student_gemmaE2b", "vllm_gemmaE2b_student", "Gemma-4-E2B student")]
SYSTEMS = ["hf_gemma31b", "gemma_readout", "student_gemmaE2b", "vllm_gemmaE2b_student"]


def idle_of(run_dir: Path) -> dict[int, float]:
    return {int(p.stem[3:]): json.loads(p.read_text())["idle_w"] for p in (run_dir / "idle").glob("gpu*.json")}


def energy_rows(run_dir: Path, system: str, idle: dict[int, float]) -> dict:
    p = run_dir / "energy" / f"{system}.jsonl"
    if not p.exists():
        return {}
    by = {}
    for r in read_jsonl(p):
        by.setdefault((r["workload"], r["batch"]), []).append(r)
    out = {}
    for (w, b), rs in by.items():
        net = np.array([(r["joules_counter"] - idle[r["gpu"]] * r["seconds"]) / r["n"] for r in rs])
        gross = np.array([r["joules_counter"] / r["n"] for r in rs])
        out[(w, b)] = {"reps": len(rs), "net_j": float(net.mean()), "net_median_j": float(np.median(net)),
                       "cv": float(net.std(ddof=1) / net.mean()) if len(rs) > 1 else None, "gross_j": float(gross.mean()),
                       "decisions_per_s": float(np.mean([r["n"] / r["seconds"] for r in rs])),
                       "other_processes_max": int(max(r["other_processes"] for r in rs)), "gpu": rs[0]["gpu"],
                       "effective_batch": rs[0].get("effective_batch", b),
                       "trace_vs_counter": float(np.mean([r["joules_trace"] / r["joules_counter"] for r in rs]))}
    return out


def quality(run_dir: Path, system: str):
    p = run_dir / "quality" / f"{system}.jsonl"
    if not p.exists():
        return None
    return {r["id"]: r for r in read_jsonl(p)}


def top(r):
    return max(r["probs"], key=r["probs"].get)


def acc(q):
    return float(np.mean([top(r) == r["gold"] for r in q.values()]))


def agree(qa, qb):
    ids = sorted(set(qa) & set(qb))
    return float(np.mean([top(qa[i]) == top(qb[i]) for i in ids])), len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--october", default=str(Path(__file__).resolve().parents[2] / "results"))
    args = ap.parse_args()
    mixed, sorted_ = RESULTS_ROOT / "bridge", RESULTS_ROOT / "bridge_sorted"
    idle = idle_of(mixed)
    summary = {"idle_w": idle, "energy": {}, "pairs": [], "quality": {}, "anchors": {}}
    rows = []
    for s in SYSTEMS:
        for order, rd in (("mixed", mixed), ("sorted", sorted_)):
            for (w, b), v in sorted(energy_rows(rd, s, idle).items(), key=lambda x: x[0][1]):
                summary["energy"][f"{s}|{order}|{b}"] = v
                rows.append({"system": s, "order": order, "batch": b, **v})
    for hf, vl, name in PAIRS:
        for order in ("mixed", "sorted"):
            for b in (1, 8, 32, 128):
                a, c = summary["energy"].get(f"{hf}|{order}|{b}"), summary["energy"].get(f"{vl}|{order}|{b}")
                if a and c:
                    summary["pairs"].append({"model": name, "order": order, "batch": b, "hf_net_j": a["net_j"],
                                             "vllm_net_j": c["net_j"], "hf_over_vllm": a["net_j"] / c["net_j"],
                                             "hf_dps": a["decisions_per_s"], "vllm_dps": c["decisions_per_s"]})
    q = {s: quality(mixed, s) for s in SYSTEMS}
    for s, v in q.items():
        if v:
            summary["quality"][s] = {"n": len(v), "accuracy": acc(v)}
    for hf, vl, name in PAIRS:
        if q[hf] and q[vl]:
            summary["quality"][f"agreement {name}"] = dict(zip(("top_answer_agreement", "n"), agree(q[hf], q[vl])))
    octo = Path(args.october)
    if octo.exists():
        for s, run in (("gemma_readout", "main"), ("student_gemmaE2b", "main")):
            old = energy_rows(octo / run, s, idle_of(octo / run))
            old_sorted = energy_rows(octo / "bucketed", s, idle_of(octo / "bucketed") or idle_of(octo / run))
            for order, src in (("mixed", old), ("sorted", old_sorted)):
                for (w, b), v in src.items():
                    new = summary["energy"].get(f"{s}|{order}|{b}")
                    if w == "main" and new:
                        summary["anchors"][f"{s}|{order}|{b}"] = {"october_net_j": v["net_j"], "bridge_net_j": new["net_j"],
                                                                  "change_pct": 100 * (new["net_j"] / v["net_j"] - 1)}
            oq = quality(octo / "main", s)
            if oq and q[s]:
                summary["anchors"][f"{s}|quality"] = dict(zip(("top_answer_agreement_with_october", "n"), agree(oq, q[s])))
    (mixed / "summary.json").write_text(json.dumps(summary, indent=1))
    if rows:
        with (mixed / "summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"idle W: {idle}")
    for r in rows:
        print(f"{r['system']:22s} {r['order']:6s} b={r['batch']:<3d} net {r['net_j']:8.2f} J  cv {r['cv'] or 0:.3f}  "
              f"{r['decisions_per_s']:6.2f}/s  others {r['other_processes_max']}")
    for p in summary["pairs"]:
        print(f"PAIR {p['model']:22s} {p['order']:6s} b={p['batch']:<3d} HF {p['hf_net_j']:7.2f} J  vLLM {p['vllm_net_j']:7.2f} J  "
              f"HF/vLLM {p['hf_over_vllm']:.2f}")
    print(json.dumps(summary["quality"], indent=1))
    print(json.dumps(summary["anchors"], indent=1))


if __name__ == "__main__":
    main()
