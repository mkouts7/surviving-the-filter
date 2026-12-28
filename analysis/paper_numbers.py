"""Recomputes every number reported in the paper from the files in ../data.
Run:  python3 analysis/paper_numbers.py   (from the repository root; needs numpy and scipy)"""
import csv, json, math, os, string, sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from core import (select_pathb_v2, select_random, select_topk, select_kleinberg, match_controls,
                  pair_stats, compare_to_random, holm, SELECTORS)
D = lambda f: os.path.join(ROOT, "data", f)
CELLS = ["generic-end", "generic-start", "context-end", "context-start"]
PROV = ["GPT-2", "SmolLM2-360M", "Pythia-410M"]
SEEDS = ["11", "22", "33"]
def hdr(t): print("\n" + "=" * 8 + " " + t + " " + "=" * 8)

F = json.load(open(D("filter_mismatch.json")))
P = json.load(open(D("position_results.json")))

# ---------------------------------------------------------------- A. filters
hdr("A0 streams identical in exp3 and exp4")
print("max |logppl(ORG, exp4) - logppl(exp3)| =",
      max(np.max(np.abs(np.array(F["ORG"][s]["orig"]) - np.array(P[s]["feats"]["logppl"]))) for s in SEEDS))

hdr("A1 agreement of organisation (Qwen2.5-0.5B) and provider filters, Spearman rho (mean over seeds)")
for p in PROV:
    print(f"  {p:13s} rho = {np.mean([stats.spearmanr(F['ORG'][s]['orig'], F[p][s]['orig'])[0] for s in SEEDS]):.3f}")

def thr(model, s, keep): return np.quantile(F[model][s]["orig"], keep)
hdr("A2 paragraphs pushed out by their canary under PROVIDER filters, keep 70% (share of originally kept paragraphs)")
push = {}
for c in CELLS:
    row = []
    for p in PROV:
        k = n = 0; dl = []
        for s in SEEDS:
            t = thr(p, s, 0.7); o = np.array(F[p][s]["orig"]); v = np.array(F[p][s]["var"][c])
            k += ((o <= t) & (v > t)).sum(); n += (o <= t).sum(); dl += list(v - o)
        row.append(100 * k / n); push[(p, c)] = (k, n)
    print(f"  {c:14s} " + "  ".join(f"{p}: {r:5.1f}%" for p, r in zip(PROV, row)) + f"   mean {np.mean(row):5.1f}%")
for p in PROV:
    print(f"  mean increase in log-ppl, {p}: " + ", ".join(
        f"{c} {np.mean([np.mean(np.array(F[p][s]['var'][c]) - np.array(F[p][s]['orig'])) for s in SEEDS]):+.3f}" for c in CELLS))

hdr("A3 paired comparisons (same paragraphs), exact McNemar, keep 70%")
def pushed_vec(p, c):
    out = []
    for s in SEEDS:
        t = thr(p, s, 0.7); o = np.array(F[p][s]["orig"]); v = np.array(F[p][s]["var"][c]); out += list(((o <= t) & (v > t)).astype(int))
    return np.array(out)
for p in PROV:
    for a, b in [("generic-end", "context-end"), ("generic-start", "context-start"), ("generic-end", "generic-start"), ("context-end", "context-start")]:
        x, y = pushed_vec(p, a), pushed_vec(p, b); n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        pv = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1
        print(f"  {p:13s} {a:14s} vs {b:14s}: only first {n10:4d}, only second {n01:4d}, p = {pv:.1e}")

hdr("A4 pushed-out rate under provider filters vs the ORGANISATION's estimated margin (keep 70%, all cells, pooled)")
for lo, hi in [(-9, 0), (0, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 9)]:
    k = n = 0
    for s in SEEDS:
        to = np.quantile(F["ORG"][s]["orig"], 0.7); m = to - np.array(F["ORG"][s]["orig"])
        for p in PROV:
            t = thr(p, s, 0.7)
            for c in CELLS:
                v = np.array(F[p][s]["var"][c]); sel = (m >= lo) & (m < hi); k += (sel & (v > t)).sum(); n += sel.sum()
    print(f"  org margin in [{lo},{hi}): {100*k/n:5.1f}% of canaries lost (n={n})")

def dlr_emp(z, K, y):
    ys = np.sort(y); M = len(ys); top = np.concatenate([np.cumsum(ys[::-1])[::-1], [0]]); mu = ys.mean(); N = len(z)
    V = np.full((N, K + 1), -1e300); V[:, 0] = 0
    for n in range(1, N):
        for k in range(1, min(K, n) + 1):
            if k == n: V[n, k] = n * mu; continue
            a, b = V[n - 1, k - 1], V[n - 1, k]; c = b - a; i = np.searchsorted(ys, c, side="right")
            V[n, k] = b + (top[i] - (M - i) * c) / M
    ch = []
    for t in range(N):
        R, B = N - t, K - len(ch)
        if B == 0: break
        if R <= B or z[t] >= V[R - 1, B] - V[R - 1, B - 1]: ch.append(t)
    return ch
def fixed(z, K, y):
    th = np.sort(y)[-K]; ch = []
    for t in range(len(z)):
        if len(ch) < K and (z[t] >= th or len(z) - t <= K - len(ch)): ch.append(t)
    return ch
YDAY = {"11": "33", "22": "11", "33": "22"}
def org_margin(s, cell=None):
    O = F["ORG"][s]; to = np.quantile(O["orig"], 0.7)
    return to - (np.array(O["orig"]) if cell is None else np.array(O["var"][cell]))

hdr("A5 survival of canaries under the provider's filter (mean over 3 seeds); selection score = org host margin")
for K in [30, 100]:
    for keep in [0.5, 0.7, 0.9]:
        for p in PROV:
            for c in CELLS:
                rr, bh, bc, tk = [], [], [], []
                for s in SEEDS:
                    sv = np.array(F[p][s]["var"][c]) <= thr(p, s, keep); m = org_margin(s); mc = org_margin(s, c)
                    rr.append(np.mean([sv[select_random(m, K, np.random.default_rng(1000 * int(s) + i))].mean() for i in range(2000)]))
                    bh.append(sv[select_pathb_v2(m, K, None, window=300)].mean()); bc.append(sv[select_pathb_v2(mc, K, None, window=300)].mean())
                    tk.append(sv[select_topk(m, K)].mean())
                print(f"  K={K:3d} keep={int(keep*100)}% {p:13s} {c:14s} Random {100*np.mean(rr):5.1f}  BPAQ-host {100*np.mean(bh):5.1f}  BPAQ-canary {100*np.mean(bc):5.1f}  TopK {100*np.mean(tk):5.1f}")

hdr("A6 online rules compared, keep 70%, K=30, context-end, host margin; 'yesterday' = another seed's stream")
for p in PROV:
    out = {k: [] for k in ["Random", "Fixed thr", "DLR", "BPAQ", "Top-K"]}
    for s in SEEDS:
        m = org_margin(s); my = org_margin(YDAY[s]); sv = np.array(F[p][s]["var"]["context-end"]) <= thr(p, s, 0.7)
        out["Random"].append(np.mean([sv[select_random(m, 30, np.random.default_rng(1000 * int(s) + i))].mean() for i in range(2000)]))
        out["Fixed thr"].append(sv[fixed(m, 30, my)].mean()); out["DLR"].append(sv[dlr_emp(m, 30, my)].mean())
        out["BPAQ"].append(sv[select_pathb_v2(m, 30, None, window=300)].mean()); out["Top-K"].append(sv[select_topk(m, 30)].mean())
    print(f"  {p:13s} " + "  ".join(f"{k} {100*np.mean(v):5.1f}%" for k, v in out.items()))

hdr("A7 H5 (fixed in advance in the notebook, not publicly registered): BPAQ-host vs 2,000 random placements, keep 70%, K=30, context-end, Holm over providers")
ps = {}
for p in PROV:
    rnd = np.zeros(2000); b = []
    for s in SEEDS:
        sv = np.array(F[p][s]["var"]["context-end"]) <= thr(p, s, 0.7); m = org_margin(s)
        rnd += np.array([sv[select_random(m, 30, np.random.default_rng(1000 * int(s) + i))].mean() for i in range(2000)]) / 3
        b.append(sv[select_pathb_v2(m, 30, None, window=300)].mean())
    ps[p] = (1 + np.sum(rnd >= np.mean(b))) / 2001; print(f"  {p:13s} BPAQ {100*np.mean(b):.1f}%  random mean {100*rnd.mean():.1f}%  p = {ps[p]:.1e}")
print("  Holm:", {k: round(v, 4) for k, v in holm(ps).items()})

# ---------------------------------------------------------------- B. Monte Carlo
hdr("B Monte Carlo (mc_results_final.csv): normalized gain, mean over 18 scenarios per drift level")
M = list(csv.DictReader(open(D("mc_results_final.csv"))))
g = lambda d, m, k="pct_oracle": [float(r[k]) for r in M if r["drift"] == d and r["method"] == m]
for m in ["Chunked1/e", "FixedThr_fill", "Kleinberg05_fill", "DLR_yday_gauss", "DLR_yday_empirical", "PathB_v2", "PathB_v2_noreset"]:
    print(f"  {m:20s} " + " ".join(f"{np.mean(g(d, m)):5.1f}" for d in ["0", "0.5", "1.0"]) + "   budget used " + " ".join(f"{np.mean(g(d, m, 'budget_used')):5.1f}" for d in ["0", "0.5", "1.0"]))
st = [r for r in M if r["regime"] == "stationary" and r["drift"] == "0"]
dt = np.mean([float(r["pct_oracle"]) for r in st if r["method"].startswith("DLR_true")]); bq = np.mean([float(r["pct_oracle"]) for r in st if r["method"] == "PathB_v2_noreset"])
print(f"  DLR with true distribution (stationary): {dt:.1f}; BPAQ {bq:.1f}; BPAQ/DLR = {100*bq/dt:.1f}%")
print("  max standard error:", max(float(r["se_pct"]) for r in M if r["method"] != "Oracle"))
impl = set(r["method"] for r in M) - {"PathB_v2_noreset", "Oracle", "DLR_true(stationary only)"}
for d in ["0", "0.5", "1.0"]:
    keys = sorted(set((r["regime"], r["N"], r["K"]) for r in M if r["drift"] == d)); w = 0; marg = []
    for k in keys:
        dd = {r["method"]: float(r["pct_oracle"]) for r in M if r["drift"] == d and (r["regime"], r["N"], r["K"]) == k}
        best = max(dd[m] for m in impl)
        if dd["PathB_v2_noreset"] >= best: w += 1
        else: marg.append(best - dd["PathB_v2_noreset"])
    print(f"  drift {d}: BPAQ best implementable in {w}/18" + (f"; losses by {min(marg):.1f}-{max(marg):.1f} points" if marg else ""))
print(f"  DLR-empirical minus BPAQ at drift 0: {np.mean(g('0','DLR_yday_empirical'))-np.mean(g('0','PathB_v2_noreset')):.1f} points")
print("  reset penalty:", [round(np.mean(g(d, "PathB_v2_noreset")) - np.mean(g(d, "PathB_v2")), 1) for d in ["0", "0.5", "1.0"]])
for W, f in [(50, "mc_window_W50_drift1.csv"), (100, "mc_window_W100_drift1.csv"), (600, "mc_window_W600_drift1.csv")]:
    rr = [float(r["pct_oracle"]) for r in csv.DictReader(open(D(f))) if r["method"] == "PathB_v2_noreset"]
    print(f"  window W={W}: {np.mean(rr):.1f} (drift 1)")
print(f"  window W=300: {np.mean(g('1.0','PathB_v2_noreset')):.1f} (drift 1)")

# ---------------------------------------------------------------- C. absorption
hdr("C1 Exp.1 (Z-matched controls): canary-suffix loss")
E1 = json.load(open(D("exp1_results.json"))); Zc = json.load(open(D("zcache.json")))
print("  surrogate latency ms/segment:", round(Zc["latency_ms"], 1))
dd, raw = {}, {}
for m in ["Random", "Kleinberg05", "PathB_v2", "TopK_oracle"]:
    rs = [r for r in E1.values() if r["method"] == m]
    eff = [np.mean((np.array(r["suffix"]["ta"]) - r["suffix"]["tb"]) - (np.array(r["suffix"]["ca"]) - r["suffix"]["cb"])) for r in rs]
    dd[m] = sum([list((np.array(r["suffix"]["ta"]) - r["suffix"]["tb"]) - (np.array(r["suffix"]["ca"]) - r["suffix"]["cb"])) for r in rs], [])
    raw[m] = stats.wilcoxon(np.array(dd[m]), alternative="less").pvalue
    print(f"  {m:12s} n={len(dd[m])} RPDnorm={np.exp(np.mean(eff)):.3f}  Z gap={np.mean([r['mean_Z_traps']-r['mean_Z_ctrls'] for r in rs]):.2f}")
print("  H1 Holm:", {k: f"{v:.1e}" for k, v in holm(raw).items()})
print("  vs Random (Mann-Whitney, Holm):", {k: round(v, 2) for k, v in holm({m: compare_to_random(dd[m], dd["Random"]) for m in dd if m != "Random"}).items()})
rng = np.random.default_rng(1); a, b = np.array(dd["PathB_v2"]), np.array(dd["Random"])
bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(20000)]
print(f"  BPAQ minus Random: {a.mean()-b.mean():+.3f} nats, 95% bootstrap CI [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]; Random effect {b.mean():+.3f}")
# regression of d on Z gap (reproduce selections)
cal = np.array(Zc["calib"]); muH, sdH, muG, sdG = cal[:, 0].mean(), cal[:, 0].std(), cal[:, 1].mean(), cal[:, 1].std()
rows = []
for seed in [42, 123, 2024, 7, 999]:
    r_ = np.random.default_rng(seed); A = np.array(Zc[str(seed)]); z = 0.5 * (A[:, 0] - muH) / sdH + 0.5 * (A[:, 1] - muG) / sdG
    for name, f in SELECTORS.items():
        tr = [int(i) for i in f(z, 30, r_)]; ct = [int(i) for i in match_controls(z, tr, r_)]
        for _ in range(2 * len(tr)): "".join(r_.choice(list(string.ascii_uppercase + string.digits), 6)); r_.integers(3)
        rr = E1[f"{seed}/{name}"]; s_ = rr["suffix"]
        assert abs(z[tr].mean() - rr["mean_Z_traps"]) < 1e-9
        for k, (i, j) in enumerate(zip(tr, ct)):
            rows.append((seed, z[i], z[j], (s_["ta"][k] - s_["tb"][k]) - (s_["ca"][k] - s_["cb"][k])))
sd_ = np.array([r[0] for r in rows]); zt = np.array([r[1] for r in rows]); zc = np.array([r[2] for r in rows]); dv = np.array([r[3] for r in rows])
X = np.column_stack([(sd_ == s).astype(float) for s in sorted(set(sd_))] + [zt, zt ** 2, zt - zc])
bta, *_ = np.linalg.lstsq(X, dv, rcond=None); res = dv - X @ bta; s2 = res @ res / (len(dv) - X.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
print(f"  pairs={len(dv)}  gap coefficient b={bta[-1]:.3f} (p={2*stats.t.sf(abs(bta[-1]/se[-1]), len(dv)-X.shape[1]):.3f}); Ztrap p={2*stats.t.sf(abs(bta[-3]/se[-3]), len(dv)-X.shape[1]):.2f}")
sdd = np.std(dv, ddof=1); dt_ = np.array([0]); za, zb = stats.norm.ppf(0.95), stats.norm.ppf(0.80)
print(f"  power: paired sd={sdd:.3f}; pairs for RPD 0.95: {((za+zb)*sdd/abs(np.log(0.95)))**2:.0f}, for 0.96: {((za+zb)*sdd/abs(np.log(0.96)))**2:.0f}")

hdr("C2 Exp.2 (randomized controls): from data/exp2_summary_output.txt (per-item file not kept)")
print("  Holm over the four H1 p-values 0.44, 0.035, 0.0037, 0.048:", {k: round(v, 3) for k, v in holm({"Random": 0.44, "Kleinberg": 0.035, "BPAQ": 0.0037, "TopK": 0.048}).items()})

hdr("C3 Exp.3 (position test, one fine-tune per seed): code-token loss")
groups = []; arow = []
for s, R in P.items():
    for c in CELLS:
        t = np.array([i["after"] - i["before"] for i in R["items"] if i["cell"] == c and i["role"] == "trap"])
        k = np.array([i["after"] - i["before"] for i in R["items"] if i["cell"] == c and i["role"] == "ctrl"])
        groups.append((t, k)); arow += [(c, x - k.mean()) for x in t]
obs = np.mean([t.mean() - k.mean() for t, k in groups]); rng = np.random.default_rng(0); null = []
for _ in range(5000):
    v = []
    for t, k in groups:
        x = np.concatenate([t, k]); rng.shuffle(x); v.append(x[:len(t)].mean() - x[len(t):].mean())
    null.append(np.mean(v))
print(f"  pooled (1200 traps): ratio {np.exp(obs):.3f}, one-sided p = {(1+np.sum(np.array(null)<=obs))/5001:.2f}")
aa = np.array([x for _, x in arow]); ty = np.array([c.split('-')[0] for c, _ in arow]); po = np.array([c.split('-')[1] for c, _ in arow])
for nm, m1, m0 in [("context-generic", ty == "context", ty == "generic"), ("start-end", po == "start", po == "end")]:
    bs = [rng.choice(aa[m1], m1.sum()).mean() - rng.choice(aa[m0], m0.sum()).mean() for _ in range(5000)]
    print(f"  {nm}: {aa[m1].mean()-aa[m0].mean():+.3f} nats, 95% CI [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
print("  minutes per seed:", [round(R["minutes"], 1) for R in P.values()])

# ---------------------------------------------------------------- D. corrections after independent review
hdr("D1 = TABLE 1 (Random) and the random ranges in the text: EXACT expectation (= share of the stream that survives)")
for keep in [0.5, 0.7, 0.9]:
    vals = []
    for p in PROV:
        for c in CELLS:
            vals.append(np.mean([np.mean(np.array(F[p][s]["var"][c]) <= thr(p, s, keep)) for s in SEEDS]))
    print(f"  keep {int(keep*100)}%: random {100*min(vals):.1f}-{100*max(vals):.1f}%")
print("  Table 1 Random column (keep 70%, context-end): " + ", ".join(
    f"{p} {100*np.mean([np.mean(np.array(F[p][s]['var']['context-end']) <= thr(p, s, 0.7)) for s in SEEDS]):.1f}" for p in PROV))

hdr("D3 margin figures with the canary margin Z^delta (keep 70%, all cells, pooled)")
for lo, hi in [(-9, 0), (0.6, 9)]:
    k = n = 0
    for s in SEEDS:
        to = np.quantile(F["ORG"][s]["orig"], 0.7)
        for c in CELLS:
            m = to - np.array(F["ORG"][s]["var"][c])
            for p in PROV:
                v = np.array(F[p][s]["var"][c]); sel = (m >= lo) & (m < hi); k += (sel & (v > thr(p, s, 0.7))).sum(); n += sel.sum()
    print(f"  canary margin in [{lo},{hi}): {100*k/n:.1f}% lost (n={n})")
print("  log-ppl increase under the organisation's model: " + ", ".join(
    f"{c} {np.mean([np.mean(np.array(F['ORG'][s]['var'][c]) - np.array(F['ORG'][s]['orig'])) for s in SEEDS]):+.3f}" for c in CELLS))

hdr("D4 Exp.3: 95% CIs resampling traps AND controls within seed x cell; power on code tokens")
rng = np.random.default_rng(7); byc = {}
for s, R in P.items():
    for c in CELLS:
        byc[(s, c)] = (np.array([i["after"] - i["before"] for i in R["items"] if i["cell"] == c and i["role"] == "trap"]),
                       np.array([i["after"] - i["before"] for i in R["items"] if i["cell"] == c and i["role"] == "ctrl"]))
def contrast(sample, f):
    eff = {k: sample(t).mean() - sample(k_).mean() for k, (t, k_) in byc.items()}
    return np.mean([eff[k] for k in eff if f(k[1]) == 1]) - np.mean([eff[k] for k in eff if f(k[1]) == 0])
for nm, f in [("context-generic", lambda c: int(c.startswith("context"))), ("start-end", lambda c: int(c.endswith("start")))]:
    obs = contrast(lambda x: x, f); bs = [contrast(lambda x: rng.choice(x, len(x)), f) for _ in range(5000)]
    print(f"  {nm}: {obs:+.3f} nats, 95% CI [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
sdT = np.std(np.concatenate([t - t.mean() for t, _ in byc.values()]), ddof=1); sdC = np.std(np.concatenate([k - k.mean() for _, k in byc.values()]), ddof=1)
for r_ in [0.95, 0.96]:
    print(f"  traps per group for 80% power at RPDnorm {r_} (code tokens, randomized controls): {2*((za+zb)*np.sqrt((sdT**2+sdC**2)/2)/abs(np.log(r_)))**2:.0f}")

hdr("D5 Exp.1 placement vs Random, TWO-sided Mann-Whitney, Holm")
two = {m: stats.mannwhitneyu(dd[m], dd["Random"], alternative="two-sided").pvalue for m in dd if m != "Random"}
print("  raw:", {k: round(v, 2) for k, v in two.items()}, " Holm:", {k: round(v, 2) for k, v in holm(two).items()})

hdr("D6 Monte Carlo: BPAQ vs BPAQ with the quantile of the Gaussian DLR threshold on the same window, W=300")
for d, f in [("0", "mc_dlr_window_drift0.csv"), ("0.5", "mc_dlr_window_drift0.5.csv"), ("1.0", "mc_dlr_window_drift1.csv")]:
    rr = list(csv.DictReader(open(D(f))))
    a_ = np.mean([float(r["pct_oracle"]) for r in rr if r["method"] == "PathB_v2_noreset"]); b_ = np.mean([float(r["pct_oracle"]) for r in rr if r["method"] == "BPAQ_DLRpace"])
    dif = []
    for k in set((r["regime"], r["N"], r["K"]) for r in rr):
        x = {r["method"]: float(r["pct_oracle"]) for r in rr if (r["regime"], r["N"], r["K"]) == k}; dif.append(abs(x["BPAQ_DLRpace"] - x["PathB_v2_noreset"]))
    print(f"  drift {d}: BPAQ {a_:.1f}, window-DLR {b_:.1f}, max per-scenario |difference| {max(dif):.2f}")
print(f"  BPAQ normalized gain in the stationary scenarios: {bq:.1f}")

hdr("D7 = TABLE 1 (Fixed, DLR, BPAQ, Top-K). Fully online and consistent: the same estimated threshold for today and yesterday (it then cancels)")
for p in PROV:
    out = {k: [] for k in ["Fixed thr", "DLR", "BPAQ", "Top-K"]}
    for s in SEEDS:
        m = -np.array(F["ORG"][s]["orig"]); my = -np.array(F["ORG"][YDAY[s]]["orig"])   # margins up to a common constant
        sv = np.array(F[p][s]["var"]["context-end"]) <= thr(p, s, 0.7)
        out["Fixed thr"].append(sv[fixed(m, 30, my)].mean()); out["DLR"].append(sv[dlr_emp(m, 30, my)].mean())
        out["BPAQ"].append(sv[select_pathb_v2(m, 30, None, window=300)].mean()); out["Top-K"].append(sv[select_topk(m, 30)].mean())
    print(f"  {p:13s} " + "  ".join(f"{k} {100*np.mean(v):5.1f}%" for k, v in out.items()))
print("  check: BPAQ/Top-K selections identical with and without the constant:",
      all(select_pathb_v2(-np.array(F["ORG"][s]["orig"]), 30, None, window=300) == select_pathb_v2(org_margin(s), 30, None, window=300) for s in SEEDS))

hdr("D8 H5: best of the 2,000 random placements (mean over seeds per draw) vs BPAQ")
for p in PROV:
    rnd = np.zeros(2000)
    for s in SEEDS:
        sv = np.array(F[p][s]["var"]["context-end"]) <= thr(p, s, 0.7); m = org_margin(s)
        rnd += np.array([sv[select_random(m, 30, np.random.default_rng(1000 * int(s) + i))].mean() for i in range(2000)]) / 3
    print(f"  {p:13s} best random draw {100*rnd.max():.1f}%")

hdr("D9 margin figures with ln(tau-hat) taken from the PREVIOUS day's stream (no look-ahead), keep 70%, all cells, pooled")
for kind in ["host", "canary"]:
    for lo, hi in [(-9, 0), (0.6, 9)]:
        k = n = 0
        for s in SEEDS:
            to = np.quantile(F["ORG"][YDAY[s]]["orig"], 0.7)
            for c in CELLS:
                m = to - np.array(F["ORG"][s]["orig"] if kind == "host" else F["ORG"][s]["var"][c])
                for p in PROV:
                    v = np.array(F[p][s]["var"][c]); sel = (m >= lo) & (m < hi); k += (sel & (v > thr(p, s, 0.7))).sum(); n += sel.sum()
        print(f"  {kind} margin in [{lo},{hi}): {100*k/n:.1f}% lost (n={n})")

hdr("D10 audit cost vs survival: filtered traps act as controls (never trained) and dilute the audit")
# Trained traps are resampled from Exp.1's trap changes (after - before, whole canary), filtered traps and
# randomized controls from Exp.1's control changes. One-sided Welch test, alpha 0.05; traps needed for 80% power.
E1p = json.load(open(D("exp1_results.json")))
TR = np.concatenate([np.array(r["suffix"]["ta"]) - r["suffix"]["tb"] for r in E1p.values()])
CT = np.concatenate([np.array(r["suffix"]["ca"]) - r["suffix"]["cb"] for r in E1p.values()])
rng10 = np.random.default_rng(10); zc = stats.norm.ppf(0.95)
def power_s(s, n, reps=3000):
    T = np.where(rng10.random((reps, n)) < s, rng10.choice(TR, (reps, n)), rng10.choice(CT, (reps, n))); C = rng10.choice(CT, (reps, n))
    return np.mean((T.mean(1) - C.mean(1)) / np.sqrt(T.var(1, ddof=1) / n + C.var(1, ddof=1) / n) < -zc)
def n80(s):
    lo, hi = 20, 8000
    while lo < hi:
        mid = (lo + hi) // 2
        if power_s(s, mid) >= 0.8: hi = mid
        else: lo = mid + 1
    return lo
print(f"  Exp.1 pooled: effect {TR.mean()-CT.mean():+.4f} nats (RPD {np.exp(TR.mean()-CT.mean()):.3f}); all traps trained: {n80(1.0)} traps")
for keep in [0.5, 0.7, 0.9]:
    sr, sb = [], []
    for p in PROV:
        for c in CELLS:
            for s in SEEDS:
                sv = np.array(F[p][s]["var"][c]) <= thr(p, s, keep)
                sr.append(sv.mean()); sb.append(sv[select_pathb_v2(org_margin(s), 30, None, window=300)].mean())
    a, b = np.mean(sr), np.mean(sb); na, nb = n80(a), n80(b)
    print(f"  keep {int(keep*100)}%, K=30: survival random {100*a:.1f}% BPAQ {100*b:.1f}% -> traps for 80% power: random {na}, BPAQ {nb}"
          f" (ratio {na/nb:.1f}; {na/30:.0f} vs {nb/30:.0f} days at K=30); 1/s^2 ratio {(b/a)**2:.1f}")
# Smarter audit for random placement: audit only traps whose canary margin (organisation's model) exceeds a cutoff,
# choosing the cutoff that minimises the canaries that must be SENT. BPAQ audits all its traps.
for keep in [0.5, 0.7]:
    best = None
    for cut in np.arange(-0.6, 1.01, 0.1):
        fr, sv_ = [], []
        for p in PROV:
            for c in CELLS:
                for s in SEEDS:
                    m = org_margin(s, c); sv = np.array(F[p][s]["var"][c]) <= thr(p, s, keep); a_ = m > cut
                    fr.append(a_.mean()); sv_.append(sv[a_].mean())
        f_, s_ = np.mean(fr), np.mean(sv_); n_ = n80(s_) / f_
        if best is None or n_ < best[0]: best = (n_, cut, f_, s_)
    print(f"  keep {int(keep*100)}%: random placement, audit only traps with canary margin > {best[1]:+.1f}: audited share {100*best[2]:.0f}%,"
          f" their survival {100*best[3]:.1f}% -> canaries to SEND for 80% power: {best[0]:.0f}")
