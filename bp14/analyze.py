from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as S
from .config import (BOOTSTRAP_N, ELECTRICITY_USD_PER_KWH, GPU_HOUR_USD, GRID_KG_PER_KWH, JEV_USD_PER_M_INPUT, PUE,
                     SYSTEMS, TOST_MARGIN, results_dir, workload_path)
from .utils import get_logger, iter_jsonl, read_jsonl

log = get_logger("analyze")
DECISION_KINDS = {"clef", "pplx", "vllm_readout", "student"}
GEN_KINDS = {"vllm_gen", "vllm_think"}
FP8_PAIRS = [("gemma_readout", "gemma_readout_fp8"), ("gemma_gen", "gemma_gen_fp8")]


def load_energy(rd: Path) -> pd.DataFrame:
    idle = {}
    for f in (rd / "idle").glob("gpu*.json"):
        d = json.loads(f.read_text())
        idle[int(d["gpu"])] = d["idle_w"]
    rows = []
    for f in (rd / "energy").glob("*.jsonl"):
        rows += list(iter_jsonl(f))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    cfg_gpu = [SYSTEMS[s]["gpu"] for s in df.system]
    df["gpu"] = df["gpu"].fillna(pd.Series(cfg_gpu, index=df.index)).astype(int) if "gpu" in df else cfg_gpu
    df["idle_w"] = df.gpu.map(idle).fillna(0.0)
    df["j_per_decision"] = df.joules_counter / df.n
    df["j_net_per_decision"] = (df.joules_counter - df.idle_w * df.seconds).clip(lower=0) / df.n
    df["decisions_per_s"] = df.n / df.seconds
    df["trace_vs_counter"] = df.joules_trace / df.joules_counter
    return df


def energy_table(df):
    g = df.groupby(["system", "kind", "precision", "workload", "batch"])
    out = g.agg(reps=("rep", "size"), n=("n", "first"), j=("j_per_decision", "mean"), j_sd=("j_per_decision", "std"),
                j_net=("j_net_per_decision", "mean"), j_net_sd=("j_net_per_decision", "std"),
                decisions_per_s=("decisions_per_s", "mean"), chunk_p50_s=("chunk_p50_s", "mean"),
                chunk_p95_s=("chunk_p95_s", "mean"), trace_vs_counter=("trace_vs_counter", "mean"),
                mean_w=("mean_w", "mean"), other_processes_max=("other_processes", "max"),
                mean_output_tokens=("mean_output_tokens", "mean")).reset_index()
    out["cv"] = out.j_sd / out.j
    return out


def _boot_ratio(a, b, n_boot, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = [rng.choice(a, len(a)).mean() / rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    return float(a.mean() / b.mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def ratios_table(df, n_boot, batch=32):
    rng = np.random.default_rng(0)
    m = df[(df.workload == "main") & (df.batch == batch)]
    rows = []
    for g in sorted(set(m[m.kind.isin(GEN_KINDS)].system)):
        for d in sorted(set(m[m.kind.isin(DECISION_KINDS)].system)):
            a = m[m.system == g].j_net_per_decision
            b = m[m.system == d].j_net_per_decision
            if len(a) and len(b) and b.mean() > 0:
                r, lo, hi = _boot_ratio(a, b, min(n_boot, 2000), rng)
                rows.append({"generative": g, "decision": d, "batch": batch, "ratio_net": r, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def load_quality(rd: Path):
    out = {}
    for f in (rd / "quality").glob("*.jsonl"):
        rows = read_jsonl(f)
        e = rd / "quality" / f"{f.stem}.energy.json"
        out[f.stem] = (rows, json.loads(e.read_text()) if e.exists() else None)
    return out


def item_correct(rows):
    return pd.Series({r["id"]: float(max(r["probs"], key=r["probs"].get) == r["gold"]) for r in rows})


def ece(rows, n_bins=15):
    conf = np.array([max(r["probs"].values()) for r in rows])
    cor = np.array([max(r["probs"], key=r["probs"].get) == r["gold"] for r in rows], float)
    order = np.argsort(conf, kind="stable")
    return float(sum(len(b) / len(conf) * abs(conf[b].mean() - cor[b].mean()) for b in np.array_split(order, n_bins) if len(b)))


def quality_table(q):
    from sklearn.metrics import f1_score
    rows = []
    for s, (recs, _) in q.items():
        for task in ["all"] + sorted({r["task"] for r in recs}):
            rr = recs if task == "all" else [r for r in recs if r["task"] == task]
            pred = [max(r["probs"], key=r["probs"].get) for r in rr]
            gold = [r["gold"] for r in rr]
            rows.append({"system": s, "task": task, "n": len(rr), "accuracy": float(np.mean([p == g for p, g in zip(pred, gold)])),
                         "macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)) if task != "all" else np.nan,
                         "ece": ece(rr)})
    return pd.DataFrame(rows)


def fp8_table(df, q, n_boot):
    rows = []
    m = df[(df.workload == "main") & (df.batch == 32)]
    for a, b in FP8_PAIRS:
        ea, eb = m[m.system == a].j_net_per_decision, m[m.system == b].j_net_per_decision
        row = {"bf16": a, "fp8": b}
        if len(ea) and len(eb):
            row["energy_saving"] = float(1 - eb.mean() / ea.mean())
        if a in q and b in q:
            ca, cb = item_correct(q[a][0]), item_correct(q[b][0])
            common = ca.index.intersection(cb.index)
            d, lo, hi = S.bootstrap_diff_ci(cb[common].to_numpy(), ca[common].to_numpy(), n_boot=n_boot, level=0.90)
            row.update(acc_bf16=ca[common].mean(), acc_fp8=cb[common].mean(), acc_diff_fp8_minus_bf16=d, lo90=lo, hi90=hi,
                       equivalent_within_1pp=S.tost_equivalent(lo, hi, TOST_MARGIN), ece_bf16=ece(q[a][0]),
                       ece_fp8=ece(q[b][0]), n_items=len(common))
        rows.append(row)
    return pd.DataFrame(rows)


def frontier_table(et, qt):
    e = et[(et.workload == "main") & (et.batch == 32)][["system", "kind", "j_net", "decisions_per_s"]]
    a = qt[qt.task == "all"][["system", "accuracy", "ece"]]
    f = e.merge(a, on="system")
    if f.empty:
        return f
    f["accuracy_per_kj"] = f.accuracy / (f.j_net / 1000)
    f["pareto"] = [not ((f.j_net <= r.j_net) & (f.accuracy >= r.accuracy) & ((f.j_net < r.j_net) | (f.accuracy > r.accuracy))).any()
                   for r in f.itertuples()]
    return f.sort_values("j_net")


def mean_input_tokens(name="main"):
    p = workload_path(name)
    if not p.exists():
        return np.nan
    recs = read_jsonl(p)
    chars = [len(r["state"]) + len(r["instructions"]) + sum(len(v) for v in r["criteria"].values()) for r in recs]
    return float(np.mean(chars) / 4.0)


def carbon_table(et):
    e = et[(et.workload == "main") & (et.batch == 32)]
    rows = []
    for r in e.itertuples():
        for pue in PUE:
            kwh = r.j_net * 1e6 / 3.6e6 * pue
            row = {"system": r.system, "pue": pue, "kwh_per_million": kwh, "electricity_usd_per_million": kwh * ELECTRICITY_USD_PER_KWH,
                   "gpu_time_usd_per_million": 1e6 / r.decisions_per_s / 3600 * GPU_HOUR_USD}
            for grid, f in GRID_KG_PER_KWH.items():
                row[f"kg_co2e_{grid}"] = kwh * f
            rows.append(row)
    tok = mean_input_tokens()
    rows.append({"system": "jev (hosted; cost only)", "pue": np.nan, "kwh_per_million": np.nan,
                 "electricity_usd_per_million": np.nan, "gpu_time_usd_per_million": np.nan,
                 "api_usd_per_million": tok * JEV_USD_PER_M_INPUT})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_N)
    args = ap.parse_args()
    rd = results_dir(args.run_name)
    out_t, out_f = rd / "tables", rd / "figures"
    out_t.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)
    df = load_energy(rd)
    if df.empty:
        log.warning("no energy rows")
        return
    q = load_quality(rd)
    et, qt = energy_table(df), quality_table(q)
    tables = {"energy": et, "ratios": ratios_table(df, args.n_boot), "quality": qt, "fp8": fp8_table(df, q, args.n_boot),
              "frontier": frontier_table(et, qt), "carbon": carbon_table(et)}
    for name, t in tables.items():
        t.to_csv(out_t / f"{name}.csv", index=False)
    log.info("tables written to %s", out_t)
    make_figures(tables, out_f)


def make_figures(tables, out_f: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    et = tables["energy"]
    m = et[(et.workload == "main") & (et.batch == 32)].sort_values("j_net")
    if len(m):
        fig, ax = plt.subplots(figsize=(7, 0.35 * len(m) + 1.5))
        ax.barh(m.system, m.j_net, xerr=m.j_net_sd.fillna(0))
        ax.set_xscale("log"); ax.set_xlabel("net joules per decision (batch 32, log scale)")
        fig.tight_layout(); fig.savefig(out_f / "energy_per_decision.png", dpi=200); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for s, g in et[et.workload == "main"].groupby("system"):
        axes[0].plot(g.batch, g.j_net, marker="o", label=s)
    L = {"len256": 256, "len1k": 1024, "len4k": 4096}
    for s, g in et[et.workload.isin(L)].groupby("system"):
        g = g.assign(tokens=g.workload.map(L)).sort_values("tokens")
        axes[1].plot(g.tokens, g.j_net, marker="o", label=s)
    for ax, xl in zip(axes, ("batch size", "input tokens")):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel("net J / decision")
    axes[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(out_f / "sweeps.png", dpi=200); plt.close(fig)
    fr = tables["frontier"]
    if len(fr):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for r in fr.itertuples():
            ax.scatter(r.j_net, r.accuracy, marker="o" if r.pareto else "x")
            ax.annotate(r.system, (r.j_net, r.accuracy), fontsize=6)
        ax.set_xscale("log"); ax.set_xlabel("net J / decision"); ax.set_ylabel("accuracy (2,000 requests)")
        fig.tight_layout(); fig.savefig(out_f / "frontier.png", dpi=200); plt.close(fig)
    log.info("figures written to %s", out_f)


if __name__ == "__main__":
    main()
