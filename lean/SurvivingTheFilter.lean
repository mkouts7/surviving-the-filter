/-
  Surviving the Filter (HAICAI 2027): Lean 4 + Mathlib proofs of Lemma 1,
  the BPAQ invariance, and the algebra of Proposition 1.

  Check online: paste this file into https://live.lean-lang.org
  (choose "Mathlib stable" if `import Mathlib` fails). The check passes
  when no error and no `sorry` warning is shown.

  Equation numbers follow the paper:
  (1) optimality equation, (2) BPAQ, (3) E A, (4) m(s).
-/
import Mathlib

namespace SurvivingTheFilter

/-! ## Part A. Lemma 1: rank counts do not change under a strictly increasing map -/

/-- Lemma 1. For a finite index set `W`, scores `z`, a strictly increasing `φ`
and any `t`, the number of `u ∈ W` with `z u < z t` equals the number with
`φ (z u) < φ (z t)`. -/
theorem rank_count_invariant {ι : Type*} (W : Finset ι) (z : ι → ℝ)
    (φ : ℝ → ℝ) (hφ : StrictMono φ) (t : ι) :
    (W.filter (fun u => z u < z t)).card =
    (W.filter (fun u => φ (z u) < φ (z t))).card := by
  congr 1
  apply Finset.filter_congr
  intro u _
  exact hφ.lt_iff_lt.symm

/-- The BPAQ decision (Definition 1): `b` canaries left, `n` paragraphs left,
window `W`, time `k`, warm-up `w0` (the paper uses `w0 = 10`). -/
noncomputable def bpaq {ι : Type*} (W : Finset ι) (z : ι → ℝ) (t : ι)
    (b n k w0 : ℕ) : Prop :=
  (1 ≤ b ∧ b = n) ∨
  (1 ≤ b ∧ w0 < k ∧ 0 < W.card ∧
    ((W.filter (fun u => z u < z t)).card : ℝ) / W.card ≥ 1 - (b : ℝ) / n)

/-- Consequence of Lemma 1: BPAQ makes the same decision for `z` and for `φ ∘ z`.
Special cases in the paper: `φ x = x + c` (another guess of `ln τ̂`)
and `φ = r` (the unknown survival curve). -/
theorem bpaq_invariant {ι : Type*} (W : Finset ι) (z : ι → ℝ) (φ : ℝ → ℝ)
    (hφ : StrictMono φ) (t : ι) (b n k w0 : ℕ) :
    bpaq W z t b n k w0 ↔ bpaq W (φ ∘ z) t b n k w0 := by
  have h : (W.filter (fun u => z u < z t)).card =
      (W.filter (fun u => (φ ∘ z) u < (φ ∘ z) t)).card :=
    rank_count_invariant W z φ hφ t
  unfold bpaq
  rw [h]

/-- Shift by a constant is strictly increasing (the case `Z_t + c` of Lemma 1). -/
theorem shift_strictMono (c : ℝ) : StrictMono (fun x : ℝ => x + c) := by
  intro a b h
  show a + c < b + c
  linarith

/-! ## Part B. Setting (optional): the filter in two equivalent forms -/

/-- (A1): `PPL ≤ τ` if and only if `L ≤ ln τ`, for `τ > 0`, where `PPL = exp L`. -/
theorem survive_iff (L τ : ℝ) (hτ : 0 < τ) :
    Real.exp L ≤ τ ↔ L ≤ Real.log τ := by
  constructor
  · intro h
    have h' := Real.log_le_log (Real.exp_pos L) h
    rwa [Real.log_exp] at h'
  · intro h
    calc Real.exp L ≤ Real.exp (Real.log τ) := Real.exp_le_exp.mpr h
      _ = τ := Real.exp_log hτ

/-! ## Part C. Proposition 1 (dilution) -/

/-- Equation (3): with `E Δ = μ + s(h+δ)` for traps and `μ + s_c h` for controls,
`E A = s δ + (s - s_c) h`. -/
theorem expected_audit (μ h δ s sc : ℝ) :
    (μ + s * (h + δ)) - (μ + sc * h) = s * δ + (s - sc) * h := by
  ring

/-- Variance of a trap when `h = 0`: for `H ~ Bernoulli(s)` we have `H^2 = H`,
so `E[(δH)^2] - (E[δH])^2 = δ^2 s - δ^2 s^2 = δ^2 s (1 - s)`. -/
theorem bernoulli_var_algebra (δ s : ℝ) :
    δ ^ 2 * s - (δ * s) ^ 2 = δ ^ 2 * s * (1 - s) := by
  ring

/-- Equation (4), the bound: with `Z = ξ_α + ξ_β`,
`m(s) = Z^2 (2σ^2 + s(1-s)δ^2) / (s^2 δ^2) ≥ m(1) / s^2`, where `m(1) = 2 Z^2 σ^2 / δ^2`,
for `0 < s ≤ 1` and `δ ≠ 0`. -/
theorem dilution_bound (Z σ δ s : ℝ) (hs0 : 0 < s) (hs1 : s ≤ 1) (hδ : δ ≠ 0) :
    Z ^ 2 * (2 * σ ^ 2 + s * (1 - s) * δ ^ 2) / (s ^ 2 * δ ^ 2)
      ≥ (2 * Z ^ 2 * σ ^ 2 / δ ^ 2) / s ^ 2 := by
  have hs : s ≠ 0 := hs0.ne'
  -- the difference of the two sides is Z^2 (1 - s) / s
  have key : Z ^ 2 * (2 * σ ^ 2 + s * (1 - s) * δ ^ 2) / (s ^ 2 * δ ^ 2)
      = (2 * Z ^ 2 * σ ^ 2 / δ ^ 2) / s ^ 2 + Z ^ 2 * (1 - s) / s := by
    field_simp
  have hpos : 0 ≤ Z ^ 2 * (1 - s) / s :=
    div_nonneg (mul_nonneg (sq_nonneg Z) (by linarith)) hs0.le
  rw [key, ge_iff_le]
  linarith

/-- The "four times" remark after Proposition 1: if `s = 1/2`, the bound gives `4 m(1)`. -/
theorem half_survival_four_times (m1 : ℝ) : m1 / (1 / 2 : ℝ) ^ 2 = 4 * m1 := by
  have h4 : ((1 : ℝ) / 2) ^ 2 = (4 : ℝ)⁻¹ := by norm_num
  rw [h4, div_inv_eq_mul, mul_comm]

/-! ## Part D. Theorem 1 (optional; the paper cites Derman, Lieberman and Ross 1972
and does not claim a machine check) -/

/-- One step of the optimality equation (1): adding a canary is at least as good
as passing exactly when `Y ≥ v_{n-1}(b) - v_{n-1}(b-1) = a_{n,b}`. -/
theorem accept_iff (y v0 v1 : ℝ) : v0 ≤ y + v1 ↔ v0 - v1 ≤ y := by
  constructor <;> intro h <;> linarith

end SurvivingTheFilter
