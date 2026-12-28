# Surviving the Filter: Optimal-Stopping Placement of Provenance Canaries

Code, data, analysis and Lean 4 proofs for the HAICAI 2027 paper *"Surviving the Filter: Optimal-Stopping Placement of Provenance Canaries for Human-Governed Enterprise LLM Use"*.

Every number reported in the paper can be recomputed from the files in `data/` with:

```bash
pip install numpy scipy
python3 analysis/paper_numbers.py      # prints every reported figure (about 20 s); compare with analysis/paper_numbers_output.txt
```

## Contents

| Path | What it is |
|---|---|
| `code/core.py` | Selection rules: BPAQ (`select_pathb_v2`), Kleinberg (2005), random, offline top-K; control matching; test helpers |
| `data/filter_loop_results.json` | Exp. 5: per trap and control, whether its text was kept by the filter and the canary loss before and after fine-tuning |
| `analysis/exp5_exploratory.py` | Exp. 5 analyses found after the run (like-for-like comparisons, effect of training a control's paragraph); output in `analysis/exp5_exploratory_output.txt` |
| `code/mc_dlr_window_variant.c` | Monte Carlo check: BPAQ whose pacing quantile is replaced by the quantile of the Gaussian DLR threshold, applied to the same window's ranks (results in `data/mc_dlr_window_*.csv`) |
| `code/mc_online_canary.c` | Monte Carlo simulation of online canary allocation (54 scenarios). Build: `gcc -O3 -o mc code/mc_online_canary.c -lm`; run: `./mc 10000 <drift>` with drift in {0, 0.5, 1.0} |
| `notebooks/exp5_filter_in_the_loop.ipynb` | Exp. 5: the provider's filter (GPT-2, keep 70%) runs before LoRA fine-tuning; BPAQ vs random placement in the same stream; audit over all sent traps (Kaggle, T4 x2, about 2 h) |
| `notebooks/exp1_llm_zmatched.ipynb` | Exp. 1: LoRA absorption, salience-matched controls (the notebook calls them "Z-matched"; its Z is a salience score, not the survival margin of the paper). BPAQ window W=100 (Kaggle, T4) |
| `notebooks/exp2_llm_randomized.ipynb` | Exp. 2: LoRA absorption, randomized controls. BPAQ window W=300 (salience score, as in Exp. 1) |
| `notebooks/exp3_canary_position.ipynb` | Exp. 3: 2x2 canary type x position, LoRA absorption, and the quality-filter test with the organisation's own model |
| `notebooks/exp4_filter_mismatch.ipynb` | Exp. 4: survival under filters built from models unknown to the organisation (GPT-2, SmolLM2-360M, Pythia-410M); no training |
| `data/filter_mismatch.json` | Exp. 4 output: log-perplexity of every paragraph with and without each canary under every model |
| `data/position_results.json` | Exp. 3 output |
| `data/exp1_results.json`, `data/zcache.json` | Exp. 1 output and surrogate salience scores |
| `data/exp2_summary_output.txt` | Exp. 2 printed summary (the per-item file of this run was not kept) |
| `data/mc_results_final.csv`, `data/mc_window_*.csv` | Monte Carlo results (`pct_oracle` = normalized gain in %) |
| `analysis/paper_numbers.py`, `analysis/paper_numbers_output.txt` | Script that recomputes every number in the paper, and its output |

## Reproducing the experiments

All notebooks run on a free Kaggle GPU (T4): *Settings -> Accelerator: GPU T4, Internet: On*, then *Save Version -> Save & Run All (Commit)*. Runtimes: Exp. 1 and 2 about 2 h each, Exp. 3 about 1 h 50 min, Exp. 4 about 25 min. Each notebook states its hypotheses and tests in its first cell; they were written before the run but not publicly registered (where a notebook says "pre-registered", read "pre-specified"). Results are written to `/kaggle/working/` and appear in the version's *Output* tab.

## Notes

- Canary codes are random six-character strings; corpus: WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`).
- The perplexity filter follows the spirit of CCNet with a neural LM instead of KenLM: keep the X% least perplexing paragraphs of the stream under the filter model.
- Exp. 1 and 2 use 400 consecutive WikiText-2 paragraphs, a salience score and three other generic canary templates; Exp. 3 and 4 use 1,600 shuffled paragraphs and the generic/contextual canaries of the paper.
- Exp. 2 numbers in the paper come from `data/exp2_summary_output.txt` only.

## Where each number of the paper comes from (`analysis/paper_numbers_output.txt`)

| Paper | Section of the output |
|---|---|
| Table 1, Random column; random ranges 37-52 / 19-30 / 69-82 % | D1 (exact expectation) |
| Table 1, Fixed / DLR / BPAQ / Top-K | D7 |
| BPAQ ranges over all canary types (93-100, 86-99, 99-100 %; 98-100 % with the canary margin); K=100 | A5 |
| H5 test, Holm p = 0.0015 | A7; best random placement 62-72 %: D8 |
| Rank correlations rho | A1 |
| 93 % / 11 % (host margin), 82 % / 2 % (canary margin) | A4, D3; same values with yesterday's threshold: D9 |
| Canary raises log-perplexity by 0.21-0.38 nats, pushes out 25-48 %; contextual vs generic | A2, A3 |
| Simulation sentence in Exp. 4 (yesterday's empirical DLR 95 -> 69 % of the offline optimum's gain over random choice, BPAQ 91 -> 90 %; DLR best in all 18 scenarios without daily shifts); BPAQ is `PathB_v2_noreset` | B. BPAQ's window starts empty every simulated day; `PathB_v2` is a variant that also cuts the window after a detected within-day shift (the 'reset penalty' line compares the two) |
| BPAQ vs BPAQ with the Gaussian DLR quantile (max difference 0.09 points) | D6 |
| LoRA Exp. 1 (RPD, Holm, salience-gap regression, power 134/211) | C1; two-sided placement test p >= 0.57: D5 |
| LoRA Exp. 2 | C2 (`data/exp2_summary_output.txt`) |
| Sect. 4, codes-only sample sizes: about 4,200 traps per group at trace ratio 0.95 (D4: 4,195) and about 15,000 at Exp. 3's observed 0.973 (4,195 x (ln 0.95 / ln 0.973)^2 = 14,730) | D4 |
| LoRA Exp. 3 (code tokens 0.973, p = 0.24, pooled over the 1,200 traps post hoc; the notebook's pre-specified tests are per cell; intervals about +-0.15 nats; power about 4,200 / 6,600 traps per group on code tokens) | C3, D4 |
| Exp. 1-3 placement, type and position effects: Holm-adjusted p >= 0.30; smallest unadjusted p = 0.10 (Exp. 2, BPAQ vs Random, Holm 0.304 over three comparisons) | D5; `data/exp2_summary_output.txt`; Exp. 3 notebook |
| Audit cost vs survival: random placement needs 4.6 times as many traps as BPAQ at keep 70% (670 vs 147) and 13.5 times at 50% (2,232 vs 165); the 1/s^2 ratios of Proposition 1 are 4.3 and 12.8 | D10 (resamples Exp. 1's per-canary changes, 142 traps for power 0.8 when all are trained; a filtered trap is treated as a control) |

Sections A5-A6 compute the threshold estimate on the same day's stream; the paper's Table 1 uses the online version (D7). For the rank-based rules (BPAQ, Top-K, random) the selections are identical either way.
| Exp. 5 paragraph: survival s = 0.876 / 0.492, trace ratio 0.86 / 0.99, p < 0.001 / 0.34, pre-specified test p = 0.001, codes alone p = 0.009 | `analysis/exp5_preregistered.py` (runs the last, pre-specified cell of the notebook on `data/filter_loop_results.json`); output in `analysis/exp5_preregistered_output.txt` |
| Exp. 5, difference of A: -0.142 nats, 95% bootstrap interval [-0.23, -0.05] (paper: ratio of trace ratios 0.87, 0.79-0.95); 5 of 5 runs | bootstrap in `analysis/exp5_exploratory.py` |
| Exp. 5, s_c = 0.960 / 0.760; post hoc h-hat = -0.113 (p = 0.015), delta-hat = -0.186 / -0.073 (p = 0.04), Proposition 1 in sample -0.154 / -0.006 vs observed -0.155 / -0.013, filtered traps vs the 140 filtered controls p = 0.59 | `analysis/exp5_exploratory_output.txt` |
| Exp. 5, runs as units: BPAQ ahead in 5 of 5 runs, sign test p = 0.031, paired t-test p = 0.012; per-run trace ratio below 1 for BPAQ p = 0.009, Random p = 0.31; 95% t-interval of the ratio of trace ratios 0.78-0.97; per-run audits detectable (p < 0.05) in 4 of 5 runs for BPAQ and 0 of 5 for Random (part 6); in Proposition 1, survival accounts for 20-50% of the gap and h for 15% (descriptive; Spearman of host log-perplexity and absorption +0.114, p = 0.003, in part 2) | part 5 of `analysis/exp5_exploratory.py`; output in `analysis/exp5_exploratory_output.txt` |

## Mathematics and Lean 4

`lean/SurvivingTheFilter.lean` states and proves, in Lean 4 with Mathlib:

- Lemma 1 (rank counts are unchanged by a strictly increasing map) and its consequence that BPAQ makes the same decisions for any guess of the cut-off and for the unknown survival curve;
- the algebra of Proposition 1: the expectation identity (3), the Bernoulli variance step and the sample-size bound (4), m(s) >= m(1)/s^2;
- the one-step comparison behind the thresholds of Theorem 1.

Theorem 1 itself is cited from Derman, Lieberman and Ross (1972) and is not claimed as machine-checked.

To check the file without installing anything, paste it into the Lean 4 web editor at https://live.lean-lang.org (choose "Mathlib stable" if `import Mathlib` fails). The check passes when the message panel shows no errors and no `sorry` warnings. Locally: create a Lake project that requires Mathlib and run `lake build`.

## Paper

- `paper/main.tex`, `paper/main.pdf`: the 6-page submission (Springer LNCS/LNNS format; `paper/llncs.cls` included).
- `paper/extended.tex`, `paper/extended.pdf`: the extended version, with every result, test and governance detail that the 6-page version shortens (full statements of the Bray and Arlotto-Gurvich bounds, all Exp. 1-5 statistics, the simulation, the codes-only sample sizes, and the full legal discussion).

Items still to be filled in before submission are printed in red.

Authors: Michael Koutsioumpos (Mediterranean College, Athens) and Evangelos Zervas (University of West Attica).
