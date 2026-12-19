import math

import numpy as np
import pytest

from bp14 import metrics as M
from bp14 import stats as S
from bp14.prompts import verbalized_probs
from bp14.readout import score_options


CIDS = {c: i for i, c in enumerate("0123456789]")}


def make_backend(target: dict[str, float]):
    inv = {v: k for k, v in CIDS.items()}

    def fn(batch):
        out = []
        for ids in batch:
            s = "".join(inv[i] for i in ids[1:])
            mass = {}
            for lab, p in target.items():
                full = lab + "]"
                if full.startswith(s) and len(full) > len(s):
                    ch = full[len(s)]
                    mass[ch] = mass.get(ch, 0.0) + p
            tot = sum(mass.values())
            out.append({CIDS[ch]: math.log(m / tot) for ch, m in mass.items()})
        return out

    return fn


@pytest.mark.parametrize("k", [3, 12, 77, 151])
def test_trie_recovers_distribution(k):
    rng = np.random.default_rng(k)
    w = rng.dirichlet(np.ones(k))
    target = {str(i + 1): float(w[i]) for i in range(k)}
    probs, diags = score_options([[999]], [k], make_backend(target), CIDS, prune=0.0)
    np.testing.assert_allclose(probs[0], w, atol=1e-9)
    assert abs(diags[0]["mass"] - 1.0) < 1e-9


def test_trie_pruning_keeps_mass():
    target = {"1": 0.9, "2": 0.0999999, "12": 1e-7}
    probs, _ = score_options([[999]], [12], make_backend(target), CIDS, prune=1e-5)
    assert probs[0][0] == pytest.approx(0.9 / 0.9999999, rel=1e-6)


def test_ece_perfect_and_overconfident():
    y = np.array([0, 1] * 50)
    P = np.eye(2)[y]
    assert M.ece_equal_mass(P, y) == pytest.approx(0.0)
    Pw = np.tile([0.99, 0.01], (100, 1))
    assert M.ece_equal_mass(Pw, y) == pytest.approx(0.49, abs=1e-9)


def test_brier_nll_accuracy():
    y = np.array([0, 1])
    P = np.array([[0.8, 0.2], [0.4, 0.6]])
    assert M.accuracy(P, y) == 1.0
    assert M.brier(P, y) == pytest.approx(((0.2**2 + 0.2**2) + (0.4**2 + 0.4**2)) / 2)
    assert M.nll(P, y) == pytest.approx(-(math.log(0.8) + math.log(0.6)) / 2)


def test_aurc_perfect_ranking():
    y = np.array([0, 0, 0, 1])
    P = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]])
    cov, risk = M.risk_coverage(P, y)
    assert risk[-1] == 0.25 and risk[0] == 0.0
    assert M.coverage_at_risk(P, y, 0.0) == 0.75


def test_holm_and_mcnemar():
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    a = np.array([1] * 20 + [0] * 0, bool); b = np.array([0] * 20, bool)
    assert S.mcnemar_exact(a, b) < 1e-4
    assert S.mcnemar_exact(a, a) == 1.0


def test_tost():
    assert S.tost_equivalent(-0.01, 0.015, 0.02)
    assert not S.tost_equivalent(-0.03, 0.01, 0.02)


import json
import time

import pandas as pd

from bp14 import analyze as AN
from bp14.bench import plan
from bp14.config import BATCH1_CAP, LENGTHS
from bp14.energy import EnergyMeter, MockNVML, idle_power, integrate, summarize


def test_integrate_constant_power():
    trace = [(t / 10, 200.0) for t in range(11)]
    assert integrate(trace) == pytest.approx(200.0)
    r = summarize(0.0, 200_000.0, 0.0, 1.0, trace)
    assert r["joules_counter"] == pytest.approx(200.0) and r["mean_w"] == 200.0


def test_mock_meter_counter_and_trace_agree():
    nv = MockNVML(idle_w=50.0, busy_w=250.0)
    meter = EnergyMeter(0, backend=nv, hz=50)
    with meter.measure() as m:
        nv.busy = True
        time.sleep(0.4)
        nv.busy = False
    r = m.result
    assert r["joules_counter"] == pytest.approx(250.0 * r["seconds"], rel=0.1)
    assert r["joules_trace"] == pytest.approx(r["joules_counter"], rel=0.15)
    assert idle_power(meter, 0.2)["idle_w"] == pytest.approx(50.0, rel=0.05)


def test_plan():
    p = plan("clef")
    assert {(c["workload"], c["batch"]) for c in p} == {("main", b) for b in (1, 8, 32, 128)} | {(k, 32) for k in LENGTHS}
    assert next(c for c in p if c["batch"] == 1)["n"] == BATCH1_CAP
    t = plan("qwen_think")
    assert all(c["workload"] == "main" and c["batch"] in (8, 32, 128) and c["n"] == 200 for c in t)
    assert all(c["n"] == 3 for c in plan("clef", limit=3))


def _energy_df():
    rows = []
    for s, kind, j in (("clef", "clef", 2.0), ("qwen_gen", "vllm_gen", 20.0), ("gemma_gen", "vllm_gen", 40.0),
                       ("gemma_gen_fp8", "vllm_gen", 30.0)):
        for rep in range(5):
            rows.append({"system": s, "kind": kind, "precision": "fp8" if "fp8" in s else "bf16", "workload": "main",
                         "batch": 32, "rep": rep, "n": 100, "joules_counter": j * 100 * (1 + 0.01 * rep),
                         "joules_trace": j * 100, "seconds": 10.0, "chunk_p50_s": 0.1, "chunk_p95_s": 0.2,
                         "mean_w": 100, "other_processes": 0, "mean_output_tokens": None})
    df = pd.DataFrame(rows)
    df["gpu"] = 0
    df["idle_w"] = 0.0
    df["j_per_decision"] = df.joules_counter / df.n
    df["j_net_per_decision"] = df.j_per_decision
    df["decisions_per_s"] = df.n / df.seconds
    df["trace_vs_counter"] = df.joules_trace / df.joules_counter
    return df


def test_ratios_frontier_carbon():
    df = _energy_df()
    r = AN.ratios_table(df, 200)
    row = r[(r.generative == "qwen_gen") & (r.decision == "clef")].iloc[0]
    assert row.ratio_net == pytest.approx(10.0, rel=0.01) and row.lo <= 10.0 <= row.hi * 1.01
    et = AN.energy_table(df)
    qt = pd.DataFrame([{"system": s, "task": "all", "accuracy": a, "ece": 0.05}
                       for s, a in (("clef", 0.80), ("qwen_gen", 0.85), ("gemma_gen", 0.70))])
    f = AN.frontier_table(et, qt).set_index("system")
    assert f.loc["clef", "pareto"] and f.loc["qwen_gen", "pareto"] and not f.loc["gemma_gen", "pareto"]
    c = AN.carbon_table(et)
    one = c[(c.system == "clef") & (c.pue == 1.1)].iloc[0]
    j = et.set_index("system").loc["clef", "j_net"]
    assert one.kwh_per_million == pytest.approx(j * 1e6 / 3.6e6 * 1.1)
    assert one.kg_co2e_EU27 == pytest.approx(one.kwh_per_million * 0.25)


def test_fp8_tost():
    df = _energy_df()
    def rows(acc_shift):
        rng = np.random.default_rng(1)
        return [{"id": f"i{k}", "task": "t", "gold": "a",
                 "probs": {"a": 0.9, "b": 0.1} if rng.random() < 0.8 + acc_shift else {"a": 0.1, "b": 0.9}} for k in range(4000)]
    q = {"gemma_gen": (rows(0.0), None), "gemma_gen_fp8": (rows(0.0), None)}
    t = AN.fp8_table(df, q, 500).set_index("bf16").loc["gemma_gen"]
    assert t.energy_saving == pytest.approx(0.25, rel=0.05) and bool(t.equivalent_within_1pp)
