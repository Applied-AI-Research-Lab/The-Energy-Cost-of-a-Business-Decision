import csv, json, sys
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
qdir = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "results/main/quality"
SEED, SPLITS, TARGET, MIN_ACC_N, BOOT = 20261124, 20, 0.95, 20, 2000
SYSTEMS = ["clef", "clef_flash", "pplx", "student_qwen2b", "student_gemmaE2b", "gemma_readout", "gemma_readout_fp8",
           "qwen_readout", "gemma_gen", "gemma_gen_fp8", "qwen_gen", "qwen_think"]


def ece(conf, correct, n_bins=15):
    order = np.argsort(conf, kind="stable")
    bins = np.array_split(order, n_bins)
    n = len(conf)
    return float(sum(len(b) / n * abs(correct[b].mean() - conf[b].mean()) for b in bins if len(b)))


def load(system):
    rows = [json.loads(l) for l in (qdir / f"{system}.jsonl").open()]
    tasks = np.array([r["task"] for r in rows])
    P, y = [], []
    for r in rows:
        opts = list(r["probs"])
        p = np.array([r["probs"][o] for o in opts], float)
        P.append(p / p.sum()); y.append(opts.index(r["gold"]))
    return P, np.array(y), tasks


def top(P):
    return np.array([p.max() for p in P]), np.array([int(p.argmax()) for p in P])


def ts_apply(P, T):
    out = []
    for p in P:
        lp = np.log(np.clip(p, 1e-12, 1.0)) / T
        q = np.exp(lp - lp.max()); out.append(q / q.sum())
    return out


def ts_fit(P, y):
    def nll(logT):
        Q = ts_apply(P, np.exp(logT))
        return -np.mean([np.log(max(q[t], 1e-12)) for q, t in zip(Q, y)])
    a, b = np.log(0.05), np.log(20.0)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(60):
        if nll(c) < nll(d): b = d
        else: a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return float(np.exp((a + b) / 2))


def logit(c):
    c = np.clip(c, 1e-6, 1 - 1e-6); return np.log(c / (1 - c))


def platt_fit(conf, correct):
    X = np.c_[np.ones_like(conf), logit(conf)]
    w = np.array([0.0, 1.0])
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -50, 50)))
        g = X.T @ (p - correct) + 1e-4 * w
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-4 * np.eye(2)
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-10: break
    return w


def platt_apply(w, conf):
    return 1 / (1 + np.exp(-np.clip(w[0] + w[1] * logit(conf), -50, 50)))


def iso_fit(conf, correct):
    u, inv = np.unique(conf, return_inverse=True)
    w = np.bincount(inv).astype(float); v = np.bincount(inv, weights=correct) / w
    out = []
    for i in range(len(u)):
        out.append([v[i], w[i], i, i])
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            m2, w2, f2, _ = out.pop(-2); m1, w1, _, l1 = out.pop()
            out.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, f2, l1])
    fitted = np.empty(len(u))
    for m, _, f, l in out: fitted[f:l + 1] = m
    return u, fitted


def iso_apply(model, conf):
    u, fitted = model
    return np.interp(conf, u, fitted)


def auroc(score, pos):
    pos = pos.astype(bool)
    if pos.all() or (~pos).all(): return float("nan")
    order = np.argsort(score, kind="stable"); ranks = np.empty(len(score)); s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def threshold_for(conf, correct, target=TARGET, min_n=MIN_ACC_N):
    best = None
    for t in np.unique(conf)[::-1]:
        acc = conf >= t
        if acc.sum() >= min_n and correct[acc].mean() >= target: best = t
    return best


def split(tasks, rng):
    a = np.zeros(len(tasks), bool)
    for t in np.unique(tasks):
        idx = np.where(tasks == t)[0]; rng.shuffle(idx); a[idx[: len(idx) // 2]] = True
    return a


out = {}
rng = np.random.default_rng(SEED)
for s in SYSTEMS:
    P, y, tasks = load(s)
    conf, pred = top(P); correct = (pred == y).astype(float)
    res = {"n": len(y), "accuracy": correct.mean(), "mean_conf": conf.mean(), "ece": ece(conf, correct), "auroc": auroc(conf, correct),
           "distinct_conf": int(len(np.unique(np.round(conf, 6)))), "share_conf_1": float(np.mean(conf >= 0.999)),
           "share_conf_ge_0.9": float(np.mean(conf >= 0.9)), "accuracy_conf_ge_0.9": float(correct[conf >= 0.9].mean())}
    e_raw, e_ts, e_pl, e_iso, cov, cacc, temps = [], [], [], [], [], [], []
    for k in range(SPLITS):
        a = split(tasks, rng)
        for fit, ev in ((a, ~a), (~a, a)):
            Pf = [P[i] for i in np.where(fit)[0]]; Pe = [P[i] for i in np.where(ev)[0]]
            T = ts_fit(Pf, y[fit]); temps.append(T)
            ce, pe = top(ts_apply(Pe, T)); e_ts.append(ece(ce, (pe == y[ev]).astype(float)))
            w = platt_fit(conf[fit], correct[fit]); e_pl.append(ece(platt_apply(w, conf[ev]), correct[ev]))
            e_iso.append(ece(iso_apply(iso_fit(conf[fit], correct[fit]), conf[ev]), correct[ev]))
            e_raw.append(ece(conf[ev], correct[ev]))
            t = threshold_for(conf[fit], correct[fit])
            if t is None: cov.append(0.0); cacc.append(float("nan"))
            else:
                acc = conf[ev] >= t; cov.append(float(acc.mean())); cacc.append(float(correct[ev][acc].mean()) if acc.any() else float("nan"))
    res.update({"ece_half_raw": float(np.mean(e_raw)), "ece_half_ts": float(np.mean(e_ts)), "ece_half_platt": float(np.mean(e_pl)),
                "ece_half_iso": float(np.mean(e_iso)), "temperature_median": float(np.median(temps)),
                "coverage_at_095": float(np.mean(cov)),
                "accuracy_of_covered": float(np.nanmean(cacc)) if not np.all(np.isnan(cacc)) else None,
                "splits_without_threshold": int(sum(c == 0 for c in cov))})
    bacc, bece = [], []
    brng = np.random.default_rng(SEED + 1)
    for _ in range(BOOT):
        i = brng.integers(0, len(y), len(y)); bacc.append(correct[i].mean()); bece.append(ece(conf[i], correct[i]))
    res["accuracy_ci95"] = [float(np.percentile(bacc, 2.5)), float(np.percentile(bacc, 97.5))]
    res["ece_ci95"] = [float(np.percentile(bece, 2.5)), float(np.percentile(bece, 97.5))]
    out[s] = res
    print(f"{s:18s} acc={res['accuracy']:.4f} conf={res['mean_conf']:.4f} ECE={res['ece']:.4f} [{res['ece_ci95'][0]:.3f},{res['ece_ci95'][1]:.3f}] "
          f"raw/TS/Platt/iso={res['ece_half_raw']:.3f}/{res['ece_half_ts']:.3f}/{res['ece_half_platt']:.3f}/{res['ece_half_iso']:.4f} "
          f"AUROC={res['auroc']:.4f} cov={res['coverage_at_095']:.4f} acc_cov={res['accuracy_of_covered']} none={res['splits_without_threshold']} "
          f">=.9 {res['share_conf_ge_0.9']:.4f}/{res['accuracy_conf_ge_0.9']:.4f} distinct={res['distinct_conf']} conf1={res['share_conf_1']:.3f}")
(here / "recomputed/recal.json").write_text(json.dumps(out, indent=1))
with (here / "recomputed/recal.csv").open("w", newline="") as fh:
    keys = [k for k in out["clef"] if not isinstance(out["clef"][k], list)]
    w = csv.writer(fh); w.writerow(["system"] + keys + ["acc_lo", "acc_hi", "ece_lo", "ece_hi"])
    for s, r in out.items(): w.writerow([s] + [r[k] for k in keys] + r["accuracy_ci95"] + r["ece_ci95"])
