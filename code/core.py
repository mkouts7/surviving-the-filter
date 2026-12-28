# ===== Core selection, matching and statistics (no GPU needed) =====
import math
import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu


def select_topk(z, K, rng=None):
    """Offline oracle: the K highest scores (only possible when the whole batch is visible)."""
    return list(np.argsort(-np.asarray(z))[:K])


def select_random(z, K, rng):
    return list(rng.choice(len(z), size=K, replace=False))


def select_kleinberg(z, K, rng):
    """Kleinberg (2005) multiple-choice secretary, applied in arrival order."""
    z = np.asarray(z)
    chosen = []

    def rec(a, b, k):
        n = b - a
        if n <= 0 or k <= 0:
            return
        if k == 1:
            m = int(n / math.e)
            bench = z[a:a + m].max() if m > 0 else -np.inf
            for i in range(a + m, b):
                if z[i] > bench:
                    chosen.append(i)
                    return
            return
        m = rng.binomial(n, 0.5)
        l = k // 2
        before = len(chosen)
        rec(a, a + m, l)
        thr = np.sort(z[a:a + m])[::-1][l - 1] if (m >= l and l > 0) else -np.inf
        c = len(chosen) - before
        for i in range(a + m, b):
            if c >= k:
                break
            if z[i] > thr:
                chosen.append(i)
                c += 1

    rec(0, len(z), K)
    return chosen


def select_pathb_v2(z, K, rng=None, window=100, warmup=10):
    """Budget-paced adaptive quantile stopping (Path B v2, no regime reset).
    Accept x_t if its rank in the recent window is at least q = 1 - remaining_budget / remaining_items."""
    z = np.asarray(z)
    N = len(z)
    buf, chosen = [], []
    for t in range(N):
        remB, remN = K - len(chosen), N - t
        if remB <= 0:
            break
        x = z[t]
        accept = False
        if remN <= remB:
            accept = True
        elif len(buf) >= warmup:
            q = 1.0 - remB / remN
            less = sum(1 for v in buf if v < x)
            accept = (less / len(buf)) >= q
        if accept:
            chosen.append(t)
        buf.append(x)
        if len(buf) > window:
            buf.pop(0)
    return chosen


SELECTORS = {
    "Random": select_random,
    "Kleinberg05": select_kleinberg,
    "PathB_v2": select_pathb_v2,
    "TopK_oracle": select_topk,
}


def match_controls(z, traps, rng):
    """For every trap, pick the not-selected paragraph of the same stream with the closest Z (without replacement)."""
    z = np.asarray(z)
    pool = [i for i in range(len(z)) if i not in set(traps)]
    ctrls = []
    for t in traps:
        j = min(pool, key=lambda i: abs(z[i] - z[t]))
        ctrls.append(j)
        pool.remove(j)
    return ctrls


def pair_stats(tb, ta, cb, ca):
    """tb/ta: trap loss before/after; cb/ca: matched control loss before/after (mean token NLL, natural log).
    d_i = (ta-tb) - (ca-cb) = log of the double-normalized perplexity ratio of pair i. d<0 means the trap was absorbed."""
    d = (np.asarray(ta) - np.asarray(tb)) - (np.asarray(ca) - np.asarray(cb))
    p = wilcoxon(d, alternative="less").pvalue if np.any(d != 0) else 1.0
    return {
        "n_pairs": int(len(d)),
        "RPD_norm_geo": float(np.exp(np.mean(d))),
        "median_d": float(np.median(d)),
        "frac_absorbed": float(np.mean(d < 0)),
        "wilcoxon_p": float(p),
    }


def compare_to_random(d_method, d_random):
    """One-sided Mann-Whitney: are this method's d values lower (stronger absorption) than Random's?"""
    return float(mannwhitneyu(d_method, d_random, alternative="less").pvalue)


def holm(pvals):
    """Holm correction. pvals: dict name -> p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for r, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - r) * p))
        out[k] = running
    return out
