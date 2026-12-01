import Std

/-! Exact loss and gradient reductions for chunked distillation (`trellis_distill.py`)
and chunked softcapped cross-entropy (`chunked_softcap_ce.py`). Covers chunked forward/backward
equivalence under `not (w > 0).any()` chunk skipping on nonnegative weights, clamped global
normalization (`max(global_weight_sum, 1e-12)`), `(k + 1)`-bucket top-k KL tail clamping and
zero-divergence preservation, per-token `text_weight` CE mixing, smooth strictly-increasing
rational softcapping `x / (1 + |x|)` (preserving `teacher_top_k` strict ordering), and
`LABEL_IGNORE_INDEX` + `zero_empty_mean` reductions. -/
namespace SynHalo.ChunkedDistill

/-- A positive width consumes one head plus at most `k` further entries.
Zero width returns no chunks and is excluded by the reduction theorems. -/
def chunksOf {α : Type} : Nat → List α → List (List α)
  | 0, _ => []
  | _ + 1, [] => []
  | k + 1, x :: xs => (x :: xs.take k) :: chunksOf (k + 1) (xs.drop k)
termination_by _ xs => xs.length
decreasing_by simp; omega

private theorem flatten_chunksOf {α : Type} (k : Nat) (xs : List α) (hk : 0 < k) :
    (chunksOf k xs).flatten = xs := by
  fun_induction chunksOf k xs with
  | case1 => omega
  | case2 => rfl
  | case3 k x xs ih => simp [ih (by omega)]

private theorem mem_of_mem_chunksOf {α : Type} {k : Nat} {xs c : List α} {e : α}
    (hk : 0 < k) (hc : c ∈ chunksOf k xs) (he : e ∈ c) : e ∈ xs := by
  rw [← flatten_chunksOf k xs hk]
  exact List.mem_flatten.mpr ⟨c, hc, he⟩

abbrev Entry := Int × Int
private def contribution (e : Entry) := e.1 * e.2

def unchunkedWeightedSum (xs : List Entry) : Int := xs.foldl (fun a e => a + contribution e) 0

private theorem fold_entries (xs : List Entry) (a : Int) :
    xs.foldl (fun t e => t + contribution e) a = a + (xs.map contribution).sum := by
  induction xs generalizing a <;> simp [*, Int.add_assoc]

private theorem sum_flatten (cs : List (List Entry)) :
    (cs.map unchunkedWeightedSum).sum = unchunkedWeightedSum cs.flatten := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    simp [unchunkedWeightedSum, fold_entries] at ih ⊢
    exact ih

def chunkedSum (k : Nat) (xs : List Entry) := ((chunksOf k xs).map unchunkedWeightedSum).sum

theorem chunkedSum_eq_unchunkedSum (chunkSize : Nat) (positive : 0 < chunkSize) (xs : List Entry) :
    chunkedSum chunkSize xs = unchunkedWeightedSum xs := by
  rw [chunkedSum, sum_flatten, flatten_chunksOf _ _ positive]

private def allZero (c : List Entry) := c.all (fun e => e.1 == 0)

private theorem zero_chunk_sum (c : List Entry) (h : allZero c = true) : unchunkedWeightedSum c = 0 := by
  simp only [unchunkedWeightedSum, fold_entries, Int.zero_add]
  induction c with
  | nil => rfl
  | cons e es ih =>
    obtain ⟨he, ht⟩ : e.1 = 0 ∧ allZero es = true := by simpa [allZero] using h
    simp [contribution, he, ih ht]

/-- With signed weights, skip all-zero chunks, not all-nonpositive chunks. -/
def chunkedSumWithSkip (k : Nat) (xs : List Entry) : Int :=
  ((chunksOf k xs).map (fun c => if allZero c then 0 else unchunkedWeightedSum c)).sum

theorem zero_weight_chunk_skip_invariant (chunkSize : Nat) (positive : 0 < chunkSize) (xs : List Entry) :
    chunkedSumWithSkip chunkSize xs = unchunkedWeightedSum xs := by
  have same (c : List Entry) : (if allZero c then 0 else unchunkedWeightedSum c) = unchunkedWeightedSum c := by
    split <;> rename_i h
    · exact (zero_chunk_sum c h).symm
    · rfl
  simpa [chunkedSumWithSkip, same, chunkedSum] using chunkedSum_eq_unchunkedSum chunkSize positive xs

/-- Shipped chunk-activity predicate in `trellis_distill._ChunkedMixedKL.forward`:
`if not bool((w > 0).any().item()): continue`. -/
def hasPosWeight (c : List Entry) : Bool := c.any (fun e => decide (0 < e.1))

def chunkedSumWithPosSkip (k : Nat) (xs : List Entry) : Int :=
  ((chunksOf k xs).map (fun c => if hasPosWeight c then unchunkedWeightedSum c else 0)).sum

private theorem nonpos_nonneg_chunk_sum_zero (c : List Entry)
    (hNoPos : hasPosWeight c = false) (hNonneg : ∀ e ∈ c, 0 ≤ e.1) :
    unchunkedWeightedSum c = 0 := by
  simp only [unchunkedWeightedSum, fold_entries, Int.zero_add]
  induction c with
  | nil => rfl
  | cons e es ih =>
    simp only [hasPosWeight, List.any_cons, Bool.or_eq_false_iff, decide_eq_false_iff_not] at hNoPos
    have he0 : e.1 = 0 := by
      have hge := hNonneg e (List.mem_cons_self ..)
      omega
    have ih' := ih hNoPos.2 (fun x hx => hNonneg x (List.mem_cons_of_mem _ hx))
    simp [contribution, he0, ih']

/-- Under nonnegative `token_weights`, skipping chunks with `not (w > 0).any()` preserves the exact sum. -/
theorem pos_weight_chunk_skip_invariant (chunkSize : Nat) (positive : 0 < chunkSize) (xs : List Entry)
    (nonneg : ∀ e ∈ xs, 0 ≤ e.1) :
    chunkedSumWithPosSkip chunkSize xs = unchunkedWeightedSum xs := by
  unfold chunkedSumWithPosSkip
  conv => rhs; rw [← flatten_chunksOf chunkSize xs positive, ← sum_flatten]
  congr 1
  apply List.map_congr_left
  intro c hc
  cases h : hasPosWeight c with
  | true => rfl
  | false =>
    exact (nonpos_nonneg_chunk_sum_zero c h (fun e he => nonneg e (mem_of_mem_chunksOf positive hc he))).symm

/-- Without `0 ≤ w`, `not (w > 0).any()` is not even chunk-size invariant. -/
theorem pos_weight_chunk_skip_fails_on_negative_weights :
    chunkedSumWithPosSkip 1 [(-1, 5), (1, 0)] ≠ chunkedSumWithPosSkip 2 [(-1, 5), (1, 0)] := by
  simp [chunkedSumWithPosSkip, chunksOf, hasPosWeight, unchunkedWeightedSum, contribution]

theorem zero_weight_gradient_mask (w dloss : Int) (hw : w = 0) : w * dloss = 0 := by simp [hw]

/-- Per-token `(weight, loss, dLoss_dHidden)` tuple for `_ChunkedMixedKL` slice-wise gradient assembly. -/
abbrev GradEntry := Int × Int × Int

def unchunkedGrad (xs : List GradEntry) : List Int :=
  xs.map (fun e => e.1 * e.2.2)

def chunkedGradWithPosSkip (k : Nat) (xs : List GradEntry) : List Int :=
  ((chunksOf k xs).map (fun c =>
    if c.any (fun e => decide (0 < e.1)) then unchunkedGrad c
    else c.map (fun _ => 0))).flatten

/-- Slice-wise gradient assembly (`grad = zeros_like(hidden); grad[part] = piece_grad` on chunks
where `(w > 0).any()`) equals the unchunked per-token gradient across all nonnegative weights. -/
theorem chunked_grad_pos_skip_eq_unchunked (chunkSize : Nat) (positive : 0 < chunkSize)
    (xs : List GradEntry) (nonneg : ∀ e ∈ xs, 0 ≤ e.1) :
    chunkedGradWithPosSkip chunkSize xs = unchunkedGrad xs := by
  unfold chunkedGradWithPosSkip
  conv => rhs; rw [← flatten_chunksOf chunkSize xs positive, unchunkedGrad, List.map_flatten]
  congr 1
  apply List.map_congr_left
  intro c hc
  cases h : c.any (fun e => decide (0 < e.1)) with
  | true => rfl
  | false =>
    simp only [List.any_eq_false] at h
    unfold unchunkedGrad
    apply List.map_congr_left
    intro e he
    have hge := nonneg e (mem_of_mem_chunksOf positive hc he)
    have hnle : ¬(0 < e.1) := of_decide_eq_false (Bool.eq_false_iff.mpr (h e he))
    have hw : e.1 = 0 := by omega
    simp [hw]

/-- Global normalizer clamp `denom = max(float(global_weight_sum), 1e-12)` in `_ChunkedMixedKL`. -/
def safeDenom (globalWeightSum eps : Rat) : Rat := max globalWeightSum eps

theorem safeDenom_pos_and_exact (globalWeightSum eps : Rat) (heps : 0 < eps) :
    0 < safeDenom globalWeightSum eps ∧
    (eps ≤ globalWeightSum → safeDenom globalWeightSum eps = globalWeightSum) ∧
    0 / safeDenom 0 eps = 0 := by
  unfold safeDenom
  refine ⟨by grind, by grind, by simp [Rat.div_def, Rat.zero_mul]⟩

/-- Numerator only: divide by positive `betaDen` to read it as a convex mixture. -/
def mixedKL (betaNum betaDen fkl rkl : Int) := (betaDen - betaNum) * fkl + betaNum * rkl

theorem mixed_kl_nonnegative {b d f r : Int} (hf : 0 ≤ f) (hr : 0 ≤ r) (hb : 0 ≤ b) (hd : b ≤ d) :
    0 ≤ mixedKL b d f r := Int.add_nonneg (Int.mul_nonneg (by omega) hf) (Int.mul_nonneg hb hr)

theorem mixed_kl_convex_bounds {b d : Int} (f r : Int) (hb : 0 ≤ b) (hd : b ≤ d) :
    d * min f r ≤ mixedKL b d f r ∧ mixedKL b d f r ≤ d * max f r := by
  have collapse (x : Int) : (d - b) * x + b * x = d * x := by rw [← Int.add_mul]; congr 1; omega
  have hc : 0 ≤ d - b := by omega
  constructor
  · rw [← collapse (min f r)]
    exact Int.add_le_add (Int.mul_le_mul_of_nonneg_left (Int.min_le_left ..) hc)
      (Int.mul_le_mul_of_nonneg_left (Int.min_le_right ..) hb)
  · rw [← collapse (max f r)]
    exact Int.add_le_add (Int.mul_le_mul_of_nonneg_left (Int.le_max_left ..) hc)
      (Int.mul_le_mul_of_nonneg_left (Int.le_max_right ..) hb)

theorem mixed_kl_endpoints (d f r : Int) : mixedKL 0 d f r = d * f ∧ mixedKL d d f r = d * r := by
  simp [mixedKL]

theorem mixed_kl_zero_preservation (b d f r : Int) (hf : f = 0) (hr : r = 0) : mixedKL b d f r = 0 := by
  simp [mixedKL, hf, hr]

/-- Clamped tail mass `(1.0 - head.sum(-1)).clamp_min(SMALLEST_MASS)` in `trellis_distill._kl_top_k`. -/
def clampedTail (headSum eps : Rat) : Rat := max (1 - headSum) eps

/-- Even if floating-point head sums slightly exceed `1`, `clampedTail` stays strictly positive so `log` is finite. -/
theorem clampedTail_pos (headSum eps : Rat) (heps : 0 < eps) :
    0 < clampedTail headSum eps := by
  unfold clampedTail; grind

/-- Coarsened `(k + 1)`-bucket Forward and Reverse KL (`trellis_distill._kl_top_k`). -/
def klTopK (ptHead psHead logPt logPs : List Rat) (ptTail psTail logPtTail logPsTail : Rat) : Rat × Rat :=
  let fkl := (List.zipWith (fun pt d => pt * d) ptHead (List.zipWith (· - ·) logPt logPs)).sum +
             ptTail * (logPtTail - logPsTail)
  let rkl := (List.zipWith (fun ps d => ps * d) psHead (List.zipWith (· - ·) logPs logPt)).sum +
             psTail * (logPsTail - logPtTail)
  (fkl, rkl)

/-- When student and teacher match on the top-k buckets (and hence share the same clamped tail),
both coarsened Forward KL and Reverse KL vanish identically. -/
theorem klTopK_zero_at_match (pHead logP : List Rat) (pTail logPTail : Rat) :
    klTopK pHead pHead logP logP pTail pTail logPTail logPTail = (0, 0) := by
  unfold klTopK
  have hz (xs ys : List Rat) :
      (List.zipWith (fun p d => p * d) xs (List.zipWith (· - ·) ys ys)).sum = 0 := by
    induction xs generalizing ys with
    | nil => simp
    | cons x xs ih =>
      cases ys with
      | nil => simp
      | cons y ys =>
        simp only [List.zipWith_cons_cons, List.sum_cons, Rat.sub_self, Rat.mul_zero, Rat.zero_add]
        exact ih ys
  rw [hz pHead logP]
  simp [Rat.sub_self, Rat.mul_zero, Rat.zero_add]

/-- Per-position `text_weight` blend `(1.0 - tw) * kl + tw * cross_entropy` (`trellis_distill.py:167`). -/
def positionLoss (tw kl ce : Rat) : Rat := (1 - tw) * kl + tw * ce

theorem positionLoss_bounds_and_nonneg (tw kl ce : Rat)
    (htw0 : 0 ≤ tw) (htw1 : tw ≤ 1) (hkl : 0 ≤ kl) (hce : 0 ≤ ce) :
    0 ≤ positionLoss tw kl ce ∧ min kl ce ≤ positionLoss tw kl ce ∧ positionLoss tw kl ce ≤ max kl ce := by
  unfold positionLoss
  have h1 : 0 ≤ 1 - tw := by grind
  have _ := Rat.mul_le_mul_of_nonneg_left (show min kl ce ≤ kl by grind) h1
  have _ := Rat.mul_le_mul_of_nonneg_left (show min kl ce ≤ ce by grind) htw0
  have _ := Rat.mul_le_mul_of_nonneg_left (show kl ≤ max kl ce by grind) h1
  have _ := Rat.mul_le_mul_of_nonneg_left (show ce ≤ max kl ce by grind) htw0
  have _ := Rat.mul_nonneg h1 hkl
  have _ := Rat.mul_nonneg htw0 hce
  refine ⟨by grind, by grind, by grind⟩

structure SoftcapModel where
  squash : Rat → Rat
  odd : ∀ x, squash (-x) = -squash x
  zero : squash 0 = 0
  bounded : ∀ x, -1 < squash x ∧ squash x < 1
  monotone : ∀ {x y}, x ≤ y → squash x ≤ squash y

def softcap (m : SoftcapModel) (s x : Rat) := s * m.squash (x / s)

theorem softcap_algebraic_properties (m : SoftcapModel) (s : Rat) (hs : 0 < s) :
    (∀ x, softcap m s (-x) = -softcap m s x) ∧ softcap m s 0 = 0 ∧
    (∀ x, -s < softcap m s x ∧ softcap m s x < s) ∧
    (∀ x y, x ≤ y → softcap m s x ≤ softcap m s y) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x
    simp only [softcap, Rat.div_def, Rat.neg_mul, m.odd, Rat.mul_neg]
  · simp [softcap, Rat.div_def, m.zero]
  · intro x
    obtain ⟨lo, hi⟩ := m.bounded (x / s)
    exact ⟨by simpa [softcap, Rat.mul_neg] using Rat.mul_lt_mul_of_pos_left lo hs,
      by simpa [softcap] using Rat.mul_lt_mul_of_pos_left hi hs⟩
  · intro x y h
    apply Rat.mul_le_mul_of_nonneg_left _ (Rat.le_of_lt hs)
    exact m.monotone (Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.mpr hs)))

/-- Rational clipping is the identity between the knees and constant beyond them. -/
def rationalClip (x : Rat) : Rat := max (-(1 / 2)) (min (1 / 2) x)

def rationalClipModel : SoftcapModel where
  squash := rationalClip
  odd := by intro x; unfold rationalClip; grind
  zero := by unfold rationalClip; grind
  bounded := by intro x; unfold rationalClip; grind
  monotone := by intro x y h; unfold rationalClip; grind

theorem rationalClipModel_nonconstant : rationalClipModel.squash 1 = 1 / 2 ∧ rationalClipModel.squash 1 ≠ 0 := by
  change rationalClip 1 = 1 / 2 ∧ rationalClip 1 ≠ 0
  unfold rationalClip
  grind

/-- Hard clipping flattens distinct logits above the knee into ties, breaking `teacher_top_k` strict ordering. -/
theorem rationalClip_breaks_strict_topk_order :
    (1 : Rat) < 2 ∧ rationalClip 1 = rationalClip 2 := by
  unfold rationalClip; grind

def absRat (x : Rat) : Rat := if x < 0 then -x else x

/-- Smooth strictly-increasing rational softcap `x / (1 + |x|) : Rat → (-1, 1)`. -/
def rationalTanh (x : Rat) : Rat := x / (1 + absRat x)

theorem rationalTanh_odd_zero_bounded (x : Rat) :
    rationalTanh (-x) = -rationalTanh x ∧
    rationalTanh 0 = 0 ∧
    -1 < rationalTanh x ∧ rationalTanh x < 1 := by
  unfold rationalTanh absRat
  refine ⟨?_, ?_, ?_, ?_⟩
  · by_cases hx : x < 0
    · have hnx : ¬(-x < 0) := by grind
      simp [hx, hnx, Rat.div_def, Rat.neg_mul]
    · by_cases hx0 : x = 0
      · subst hx0; simp [Rat.div_def]
      · have hnx : -x < 0 := by grind
        simp [hx, hnx, Rat.div_def, Rat.neg_mul]
  · simp [Rat.div_def]
  · have hpos : 0 < 1 + (if x < 0 then -x else x) := by grind
    exact (Rat.lt_div_iff hpos).mpr (by grind)
  · have hpos : 0 < 1 + (if x < 0 then -x else x) := by grind
    exact (Rat.div_lt_iff hpos).mpr (by grind)

theorem rationalTanh_strictMono {x y : Rat} (hxy : x < y) :
    rationalTanh x < rationalTanh y := by
  unfold rationalTanh absRat
  have hxpos : 0 < 1 + (if x < 0 then -x else x) := by grind
  have hypos : 0 < 1 + (if y < 0 then -y else y) := by grind
  rw [Rat.div_lt_iff hxpos]
  have hmul : x * (1 + (if y < 0 then -y else y)) < y * (1 + (if x < 0 then -x else x)) := by
    by_cases hx : x < 0 <;> by_cases hy : y < 0
    · simp only [hx, hy, ↓reduceIte]
      have h1 : x * (1 + -y) = x - x * y := by rw [Rat.mul_add, Rat.mul_one, Rat.mul_neg]; grind
      have h2 : y * (1 + -x) = y - x * y := by rw [Rat.mul_add, Rat.mul_one, Rat.mul_neg, Rat.mul_comm y x]; grind
      grind
    · simp only [hx, hy, ↓reduceIte]
      have hneg : 0 < (-x) * (1 + y) := Rat.mul_pos (by grind) (by grind)
      have hxlt : x * (1 + y) < 0 := by rw [Rat.neg_mul] at hneg; grind
      have hyge : 0 ≤ y * (1 + -x) := Rat.mul_nonneg (by grind) (by grind)
      grind
    · grind
    · simp only [hx, hy, ↓reduceIte]
      have h1 : x * (1 + y) = x + x * y := by rw [Rat.mul_add, Rat.mul_one]
      have h2 : y * (1 + x) = y + x * y := by rw [Rat.mul_add, Rat.mul_one, Rat.mul_comm y x]
      grind
  have hdiv : x * (1 + (if y < 0 then -y else y)) / (1 + (if y < 0 then -y else y)) <
              y * (1 + (if x < 0 then -x else x)) / (1 + (if y < 0 then -y else y)) :=
    Rat.mul_lt_mul_of_pos_right hmul (Rat.inv_pos.mpr hypos)
  have hlhs : x * (1 + (if y < 0 then -y else y)) / (1 + (if y < 0 then -y else y)) = x := by
    rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel _ (by grind), Rat.mul_one]
  have hrhs : y * (1 + (if x < 0 then -x else x)) / (1 + (if y < 0 then -y else y)) =
              y / (1 + (if y < 0 then -y else y)) * (1 + (if x < 0 then -x else x)) := by
    simp [Rat.div_def, Rat.mul_assoc, Rat.mul_comm (1 + if x < 0 then -x else x)]
  rw [hlhs, hrhs] at hdiv
  exact hdiv

def rationalTanhModel : SoftcapModel where
  squash := rationalTanh
  odd := fun x => (rationalTanh_odd_zero_bounded x).1
  zero := (rationalTanh_odd_zero_bounded 0).2.1
  bounded := fun x => ⟨(rationalTanh_odd_zero_bounded x).2.2.1, (rationalTanh_odd_zero_bounded x).2.2.2⟩
  monotone := by
    intro x y hxy
    by_cases hlt : x < y
    · exact Rat.le_of_lt (rationalTanh_strictMono hlt)
    · have heq : x = y := by grind
      subst heq
      exact Rat.le_refl

/-- Shipped `capped_log_probs` softcap gate (`if softcap > 0.0: softcap * tanh(x / softcap) else x`). -/
def gatedSoftcap (squash : Rat → Rat) (s x : Rat) : Rat :=
  if 0 < s then s * squash (x / s) else x

/-- Whether `s > 0` (softcapped) or `s ≤ 0` (uncapped identity), `gatedSoftcap` strictly preserves
logit ordering (`x < y → gatedSoftcap squash s x < gatedSoftcap squash s y`), guaranteeing `topk` rank invariance. -/
theorem gatedSoftcap_order_preserving (squash : Rat → Rat)
    (hStrict : ∀ {a b : Rat}, a < b → squash a < squash b)
    (s x y : Rat) (hxy : x < y) :
    gatedSoftcap squash s x < gatedSoftcap squash s y := by
  unfold gatedSoftcap
  by_cases hs : 0 < s
  · simp only [hs, ↓reduceIte]
    apply Rat.mul_lt_mul_of_pos_left _ hs
    apply hStrict
    exact Rat.mul_lt_mul_of_pos_right hxy (Rat.inv_pos.mpr hs)
  · simp [hs, hxy]

/-- Per-row `LABEL_IGNORE_INDEX` masked sum reduction (`chunked_softcap_ce._ChunkedSoftcapCE.forward`). -/
def maskedCELoss (ignoreIdx : Int) (rows : List (Int × Int)) : Int :=
  (rows.map (fun (target, ce) => if target == ignoreIdx then 0 else ce)).sum

private theorem sum_int_flatten (xss : List (List Int)) :
    (xss.map List.sum).sum = xss.flatten.sum := by
  induction xss with
  | nil => rfl
  | cons xs xss ih =>
    have hAppend (a b : List Int) : (a ++ b).sum = a.sum + b.sum := by
      induction a with
      | nil => simp
      | cons h t iht => simp [iht, Int.add_assoc]
    simp [hAppend, ih]

def chunkedMaskedCELoss (k : Nat) (ignoreIdx : Int) (rows : List (Int × Int)) : Int :=
  ((chunksOf k rows).map (maskedCELoss ignoreIdx)).sum

theorem chunkedMaskedCELoss_eq_unchunked (chunkSize : Nat) (positive : 0 < chunkSize)
    (ignoreIdx : Int) (rows : List (Int × Int)) :
    chunkedMaskedCELoss chunkSize ignoreIdx rows = maskedCELoss ignoreIdx rows := by
  unfold chunkedMaskedCELoss maskedCELoss
  have hMap : (chunksOf chunkSize rows).map (fun r => (r.map (fun (target, ce) => if target == ignoreIdx then 0 else ce)).sum) =
      ((chunksOf chunkSize rows).map (List.map (fun (target, ce) => if target == ignoreIdx then 0 else ce))).map List.sum := by
    rw [List.map_map]
    rfl
  rw [hMap, sum_int_flatten, ← List.map_flatten, flatten_chunksOf chunkSize rows positive]

/-- Safe denominator and mean reduction for `zero_empty_mean=True` (`chunked_softcap_ce.py:87-89`):
`safe_denom = torch.where(denominator == 0, 1, denominator)` and `torch.where(denominator == 0, 0, loss / safe_denom)`. -/
def safeCountDenom (count : Nat) : Rat :=
  if count == 0 then 1 else (count : Rat)

def zeroEmptyMean (lossSum : Rat) (count : Nat) : Rat :=
  if count == 0 then 0 else lossSum / safeCountDenom count

theorem zeroEmptyMean_safe_and_exact (lossSum : Rat) (count : Nat) :
    0 < safeCountDenom count ∧
    zeroEmptyMean lossSum 0 = 0 ∧
    (0 < count → zeroEmptyMean lossSum count = lossSum / (count : Rat)) := by
  unfold zeroEmptyMean safeCountDenom
  refine ⟨?_, rfl, ?_⟩
  · by_cases hc : count = 0
    · subst hc; decide
    · have hne : (count == 0) = false := beq_false_of_ne hc
      simp only [hne, Bool.false_eq_true, ↓reduceIte]
      have hnz : ((count : Nat) : Rat) ≠ 0 := by
        intro hr
        have hnum : ((count : Nat) : Int) = 0 := congrArg Rat.num hr
        omega
      grind
  · intro hpos
    have hne : (count == 0) = false := beq_false_of_ne (by omega)
    simp [hne]

#print axioms chunkedSum_eq_unchunkedSum
#print axioms zero_weight_chunk_skip_invariant
#print axioms pos_weight_chunk_skip_invariant
#print axioms pos_weight_chunk_skip_fails_on_negative_weights
#print axioms zero_weight_gradient_mask
#print axioms chunked_grad_pos_skip_eq_unchunked
#print axioms safeDenom_pos_and_exact
#print axioms mixed_kl_nonnegative
#print axioms mixed_kl_convex_bounds
#print axioms mixed_kl_endpoints
#print axioms mixed_kl_zero_preservation
#print axioms clampedTail_pos
#print axioms klTopK_zero_at_match
#print axioms positionLoss_bounds_and_nonneg
#print axioms softcap_algebraic_properties
#print axioms rationalClipModel_nonconstant
#print axioms rationalClip_breaks_strict_topk_order
#print axioms rationalTanh_odd_zero_bounded
#print axioms rationalTanh_strictMono
#print axioms gatedSoftcap_order_preserving
#print axioms chunkedMaskedCELoss_eq_unchunked
#print axioms zeroEmptyMean_safe_and_exact

end SynHalo.ChunkedDistill
