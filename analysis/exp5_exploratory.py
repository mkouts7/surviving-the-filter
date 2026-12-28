import json, numpy as np
R = json.load(open(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "data", "filter_loop_results.json"))); seeds = sorted(R, key=int)
rng = np.random.default_rng(1)
def rows(m="sfx"):
    out = []
    for s in seeds:
        for x in R[s]["items"]:
            out.append(dict(seed=s, arm=x["arm"], trap=x["role"] == "trap", kept=x["kept"], host=x["host_logppl"], prov=x["prov_logppl"],
                            d=x[m + "_a"] - x[m + "_b"]))
    return out
for m in ["sfx", "code"]:
    X = rows(m)
    print(f"\n===== {m}: mean change (after-before) by group, per seed  [n] =====")
    G = [("trap kept (canary trained)", True, True), ("trap filtered (nothing trained)", True, False),
         ("ctrl host kept (host trained, canary not)", False, True), ("ctrl host filtered (nothing trained)", False, False)]
    for name, t, k in G:
        v = [np.mean([r["d"] for r in X if r["seed"] == s and r["trap"] == t and r["kept"] == k]) for s in seeds]
        n = [sum(1 for r in X if r["seed"] == s and r["trap"] == t and r["kept"] == k) for s in seeds]
        print(f"  {name:44s} " + "  ".join(f"{a:+.3f}[{b}]" for a, b in zip(v, n)) + f"   mean {np.mean(v):+.3f}")
    def strat(t1, k1, t2, k2, perm=20000):
        """seed-stratified difference of means (group1 - group2) with permutation p (two-sided)."""
        obs, nulls = [], []
        for s in seeds:
            a = np.array([r["d"] for r in X if r["seed"] == s and r["trap"] == t1 and r["kept"] == k1])
            b = np.array([r["d"] for r in X if r["seed"] == s and r["trap"] == t2 and r["kept"] == k2])
            obs.append(a.mean() - b.mean()); z = np.concatenate([a, b]); zz = z[np.argsort(rng.random((perm, len(z))), 1)]
            nulls.append(zz[:, :len(a)].mean(1) - zz[:, len(a):].mean(1))
        o = np.mean(obs); nu = np.mean(nulls, 0)
        return o, (1 + np.sum(np.abs(nu) >= abs(o))) / (perm + 1)
    for name, args in [("canary absorption: trap kept - ctrl host kept", (True, True, False, True)),
                       ("H8 like-for-like: trap filtered - ctrl host filtered", (True, False, False, False)),
                       ("host training effect: ctrl host kept - ctrl host filtered", (False, True, False, False))]:
        o, p = strat(*args); print(f"  {name:58s} {o:+.4f} nats, two-sided p = {p:.3f}")
# ---- part 2: absorption per arm, host-training effect, additive model ----
from scipy import stats
rng = np.random.default_rng(2)
def D(s, arm, trap, kept, m="sfx"):
    return np.array([x[m + "_a"] - x[m + "_b"] for x in R[s]["items"] if (arm is None or x["arm"] == arm) and (x["role"] == "trap") == trap and (kept is None or x["kept"] == kept)])
print("controls whose host paragraph was kept (trained): " + ", ".join(
    f"{a} {100*np.mean([x['kept'] for s in seeds for x in R[s]['items'] if x['arm']==a and x['role']=='ctrl']):.1f}%" for a in ["BPAQ", "Random"]))
for m in ["sfx", "code"]:
    print(f"\n--- {m} ---")
    # clean absorption per arm: trap kept - ctrl kept, same arm & seed
    c = {a: [D(s, a, True, True, m).mean() - D(s, a, False, True, m).mean() for s in seeds] for a in ["BPAQ", "Random"]}
    for a in c: print(f"  clean absorption per trained canary, {a:6s}: per seed " + " ".join(f"{v:+.3f}" for v in c[a]) + f" | mean {np.mean(c[a]):+.4f}")
    # permutation test of the arm difference in clean absorption (shuffle arm labels among kept traps and among kept controls within seed)
    obs = np.mean(c["BPAQ"]) - np.mean(c["Random"]); nulls = []
    P = 20000
    for s in seeds:
        out = []
        for trap in [True, False]:
            a, b = D(s, "BPAQ", trap, True, m), D(s, "Random", trap, True, m); z = np.concatenate([a, b])
            zz = z[np.argsort(rng.random((P, len(z))), 1)]; out.append(zz[:, :len(a)].mean(1) - zz[:, len(a):].mean(1))
        nulls.append(out[0] - out[1])
    nu = np.mean(nulls, 0); p = (1 + np.sum(np.abs(nu) >= abs(obs))) / (P + 1)
    # bootstrap ratio
    bt = {}
    for a in ["BPAQ", "Random"]:
        per = []
        for s in seeds:
            T, C = D(s, a, True, True, m), D(s, a, False, True, m)
            per.append(rng.choice(T, (5000, len(T))).mean(1) - rng.choice(C, (5000, len(C))).mean(1))
        bt[a] = np.mean(per, 0)
    lo, hi = np.percentile(bt["BPAQ"] / bt["Random"], [2.5, 97.5])
    print(f"  difference BPAQ - Random {obs:+.4f}, two-sided p = {p:.2f}; ratio {np.mean(c['BPAQ'])/np.mean(c['Random']):.2f} [95% {lo:.2f}, {hi:.2f}]")
    # host perplexity among canary-trained traps vs their kept controls: does absorption depend on how 'smooth' the host is?
    xs, ys = [], []
    for s in seeds:
        cm = D(s, None, False, True, m).mean()
        for x in R[s]["items"]:
            if x["role"] == "trap" and x["kept"]:
                xs.append(x["host_logppl"]); ys.append(x[m + "_a"] - x[m + "_b"] - cm)
    xs, ys = np.array(xs), np.array(ys)
    r, pr = stats.spearmanr(xs, ys)
    print(f"  among canary-trained traps: Spearman(host log-ppl, absorption) = {r:+.3f}, p = {pr:.3f} (positive = smoother hosts absorb more)")
    # per-seed audit effects (all sent traps vs all controls) for the record
    print("  audit effect per seed (BPAQ / Random): " + "  ".join(
        f"{s}: {D(s,'BPAQ',True,None,m).mean()-D(s,'BPAQ',False,None,m).mean():+.3f}/{D(s,'Random',True,None,m).mean()-D(s,'Random',False,None,m).mean():+.3f}" for s in seeds))
# simple additive model check: d = base_seed + h*[host trained] + c*[canary trained]
import itertools
Y, Xm = [], []
for i, s in enumerate(seeds):
    for x in R[s]["items"]:
        row = [1.0 if j == i else 0.0 for j in range(len(seeds))] + [1.0 if x["kept"] else 0.0, 1.0 if (x["kept"] and x["role"] == "trap") else 0.0,
               1.0 if (x["arm"] == "BPAQ" and x["kept"] and x["role"] == "trap") else 0.0]
        Xm.append(row); Y.append(x["sfx_a"] - x["sfx_b"])
Xm, Y = np.array(Xm), np.array(Y); beta, *_ = np.linalg.lstsq(Xm, Y, rcond=None)
res = Y - Xm @ beta; s2 = res @ res / (len(Y) - Xm.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(Xm.T @ Xm)))
print("\nadditive model (whole canary): host trained h = %+.3f (se %.3f), canary trained c = %+.3f (se %.3f), extra c in BPAQ hosts = %+.3f (se %.3f)"
      % (beta[-3], se[-3], beta[-2], se[-2], beta[-1], se[-1]))

# ---- part 3: bootstrap interval of the primary difference (A_BPAQ - A_Random) and runs in which BPAQ is ahead ----
rng3 = np.random.default_rng(3); NB = 10000
def DA(s, arm, role): return np.array([x["sfx_a"] - x["sfx_b"] for x in R[s]["items"] if x["arm"] == arm and x["role"] == role])
bA = {a: np.mean([rng3.choice(DA(s, a, "trap"), (NB, 100)).mean(1) - rng3.choice(DA(s, a, "ctrl"), (NB, 100)).mean(1) for s in seeds], 0) for a in ["BPAQ", "Random"]}
print("\nA_BPAQ - A_Random, 95%% bootstrap interval: [%.3f, %.3f] nats" % tuple(np.percentile(bA["BPAQ"] - bA["Random"], [2.5, 97.5])))
print("runs in which the BPAQ audit effect is more negative:", sum(DA(s, "BPAQ", "trap").mean() - DA(s, "BPAQ", "ctrl").mean()
      < DA(s, "Random", "trap").mean() - DA(s, "Random", "ctrl").mean() for s in seeds), "of", len(seeds))

# ---- part 4: Proposition 1 of the paper, E[A] = s*delta + (s - s_c)*h, evaluated in sample ----
# delta per arm: canary-trained traps vs controls whose paragraph was trained; h pooled: controls kept vs controls filtered.
def DD(s, arm, trap, kept):
    return np.array([x["sfx_a"] - x["sfx_b"] for x in R[s]["items"] if (arm is None or x["arm"] == arm) and (x["role"] == "trap") == trap and (kept is None or x["kept"] == kept)])
h_hat = np.mean([DD(s, None, False, True).mean() - DD(s, None, False, False).mean() for s in seeds])
print("\nProposition 1 in sample (h pooled over arms): h_hat = %+.4f" % h_hat)
for arm in ["BPAQ", "Random"]:
    d_hat = np.mean([DD(s, arm, True, True).mean() - DD(s, arm, False, True).mean() for s in seeds])
    s_t = np.mean([x["kept"] for s in seeds for x in R[s]["items"] if x["arm"] == arm and x["role"] == "trap"])
    s_c = np.mean([x["kept"] for s in seeds for x in R[s]["items"] if x["arm"] == arm and x["role"] == "ctrl"])
    A = np.mean([DD(s, arm, True, None).mean() - DD(s, arm, False, None).mean() for s in seeds])
    print(f"  {arm:6s} s={s_t:.3f} s_c={s_c:.3f} delta_hat={d_hat:+.4f} -> s*delta+(s-s_c)*h = {s_t*d_hat+(s_t-s_c)*h_hat:+.4f}; observed A = {A:+.4f}")

# ---- part 5: runs as units (sign test, paired t-test) and the share of the gap that Proposition 1 attributes to survival ----
from scipy import stats as _st
runA = {a: np.array([DA(s, a, "trap").mean() - DA(s, a, "ctrl").mean() for s in seeds]) for a in ["BPAQ", "Random"]}
dif = runA["BPAQ"] - runA["Random"]
print("\nper-run A_BPAQ - A_Random:", " ".join("%s %+.3f" % (s, d) for s, d in zip(seeds, dif)))
print("  mean %+.3f, sd %.3f; exact sign test (one-sided) p = %.4f; paired t-test (one-sided) p = %.4f"
      % (dif.mean(), dif.std(ddof=1), 0.5 ** len(dif) if np.all(dif < 0) else _st.binomtest(int(np.sum(dif < 0)), len(dif), 0.5, alternative="greater").pvalue,
         _st.ttest_1samp(dif, 0, alternative="less").pvalue))
for a in ["BPAQ", "Random"]:
    print("  per-run A, %s: one-sample t-test (one-sided, A < 0) p = %.4f" % (a, _st.ttest_1samp(runA[a], 0, alternative="less").pvalue))
s1, sc1 = [np.mean([x["kept"] for s in seeds for x in R[s]["items"] if x["arm"] == "BPAQ" and x["role"] == r]) for r in ("trap", "ctrl")]
s0, sc0 = [np.mean([x["kept"] for s in seeds for x in R[s]["items"] if x["arm"] == "Random" and x["role"] == r]) for r in ("trap", "ctrl")]
gap = np.mean([DD(s, "BPAQ", True, None).mean() - DD(s, "BPAQ", False, None).mean() for s in seeds]) - \
      np.mean([DD(s, "Random", True, None).mean() - DD(s, "Random", False, None).mean() for s in seeds])
for arm in ["Random", "BPAQ"]:
    d = np.mean([DD(s, arm, True, True).mean() - DD(s, arm, False, True).mean() for s in seeds])
    pred = (s1 * d + (s1 - sc1) * h_hat) - (s0 * d + (s0 - sc0) * h_hat)
    print("  delta held at the %s value %+.3f: Proposition 1 gives a gap of %+.4f, %.0f%% of the observed %+.4f" % (arm, d, pred, 100 * pred / gap, gap))
# survival-only and h-only shares of the gap (paper, Exp. 5), and a run-level t-interval for the ratio of trace ratios
for arm in ["Random", "BPAQ"]:
    d = np.mean([DD(s, arm, True, True).mean() - DD(s, arm, False, True).mean() for s in seeds])
    print("  delta at the %s value: survival term (s_B - s_R)*delta = %+.4f (%.0f%% of the gap); h term = %+.4f (%.0f%%)"
          % (arm, (s1 - s0) * d, 100 * (s1 - s0) * d / gap, ((s1 - sc1) - (s0 - sc0)) * h_hat, 100 * ((s1 - sc1) - (s0 - sc0)) * h_hat / gap))
tq = _st.t.ppf(0.975, len(dif) - 1); se = dif.std(ddof=1) / np.sqrt(len(dif))
print("  run-level 95%% t-interval of exp(A_BPAQ - A_Random): %.2f-%.2f" % (np.exp(dif.mean() - tq * se), np.exp(dif.mean() + tq * se)))

# ---- part 6: per-run audits (one-sided permutation test, 100 traps vs 100 controls per arm and run) ----
rng6 = np.random.default_rng(0); B6 = 20000
print("\nper-run audit, one-sided permutation p (A < 0):")
det = {"BPAQ": 0, "Random": 0}
for s in seeds:
    line = []
    for arm in ["BPAQ", "Random"]:
        T, C = DA(s, arm, "trap"), DA(s, arm, "ctrl"); allv = np.concatenate([T, C]); n = len(T)
        A = T.mean() - C.mean()
        perm = np.array([(lambda p: p[:n].mean() - p[n:].mean())(rng6.permutation(allv)) for _ in range(B6)])
        p = (1 + np.sum(perm <= A)) / (B6 + 1); det[arm] += p < 0.05
        line.append("%s A=%+.3f p=%.3f" % (arm, A, p))
    print("  run", s, " | ".join(line))
print("  runs with p < 0.05: BPAQ %d of %d, Random %d of %d" % (det["BPAQ"], len(seeds), det["Random"], len(seeds)))
