from __future__ import annotations

import numpy as np
import pandas as pd

from .analyze import DECISION_KINDS, GEN_KINDS, energy_table, load_energy
from .config import results_dir
from .utils import get_logger, read_jsonl

log = get_logger("bucketing")


def compare(main: pd.DataFrame, buck: pd.DataFrame) -> pd.DataFrame:
    keys = ["system", "kind", "workload", "batch"]
    a = energy_table(main[main.workload == "main"])[keys + ["j_net", "decisions_per_s", "cv"]]
    b = energy_table(buck)[keys + ["reps", "j_net", "decisions_per_s", "cv", "other_processes_max"]]
    out = b.merge(a, on=keys, suffixes=("_length", "_natural"), how="left")
    out["j_net_change"] = out.j_net_length / out.j_net_natural - 1
    out["speedup"] = out.decisions_per_s_length / out.decisions_per_s_natural
    return out.sort_values(["kind", "system", "batch"])


def preds_check(rd_main, rd_buck) -> pd.DataFrame:
    rows = []
    for f in sorted((rd_buck / "preds").glob("*.jsonl")):
        system, _, b = f.stem.split(".")
        qp = rd_main / "quality" / f"{system}.jsonl"
        if not qp.exists():
            continue
        q = {r["id"]: r for r in read_jsonl(qp)}
        p = [r for r in read_jsonl(f) if r["id"] in q]
        top = lambda d: max(d, key=d.get)
        agree = np.mean([top(r["probs"]) == top(q[r["id"]]["probs"]) for r in p])
        dmax = max(max(abs(r["probs"][k] - q[r["id"]]["probs"].get(k, 0.0)) for k in r["probs"]) for r in p)
        rows.append({"system": system, "batch": int(b[1:]), "n": len(p), "argmax_agreement": agree,
                     "max_abs_prob_diff": dmax,
                     "acc_length": np.mean([top(r["probs"]) == r["gold"] for r in p]),
                     "acc_natural": np.mean([top(q[r["id"]]["probs"]) == r["gold"] for r in p])})
    return pd.DataFrame(rows)


def ratios_b32(main: pd.DataFrame, buck: pd.DataFrame) -> pd.DataFrame:
    e_b = energy_table(buck[buck.batch == 32]).assign(order="length")
    e_m = energy_table(main[(main.workload == "main") & (main.batch == 32)]).assign(order="natural")
    e = pd.concat([e_b, e_m[~e_m.system.isin(e_b.system)]])
    dec, gen = e[e.kind.isin(DECISION_KINDS)], e[e.kind.isin(GEN_KINDS)]
    rows = [{"generative": g.system, "decision": d.system, "order_gen": g.order, "order_dec": d.order,
             "j_gen": g.j_net, "j_dec": d.j_net, "ratio": g.j_net / d.j_net}
            for g in gen.itertuples() for d in dec.itertuples()]
    return pd.DataFrame(rows)


def main():
    rd_main, rd_buck = results_dir("main"), results_dir("bucketed")
    main_df, buck_df = load_energy(rd_main), load_energy(rd_buck)
    if buck_df.empty:
        raise SystemExit("no bucketed rows yet")
    td = rd_buck / "tables"
    td.mkdir(parents=True, exist_ok=True)
    c = compare(main_df, buck_df)
    c.to_csv(td / "bucketing.csv", index=False)
    pc = preds_check(rd_main, rd_buck)
    pc.to_csv(td / "bucketing_preds.csv", index=False)
    r = ratios_b32(main_df, buck_df)
    r.to_csv(td / "bucketing_ratios.csv", index=False)
    pd.set_option("display.width", 200)
    print(c[["system", "batch", "reps", "j_net_natural", "j_net_length", "j_net_change", "decisions_per_s_natural",
             "decisions_per_s_length", "cv_length", "other_processes_max"]].round(3).to_string(index=False))
    print(pc.round(4).to_string(index=False))
    print(r.pivot(index="generative", columns="decision", values="ratio").round(2).to_string())
    log.info("tables -> %s", td)


if __name__ == "__main__":
    main()
