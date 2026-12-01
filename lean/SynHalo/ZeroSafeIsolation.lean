import Std

/-! Value-level non-finite isolation for masked reductions, clean-multiply-poison GEMMs,
Split-D wide-head attention, lagged short convolutions, and Mamba-2 SSD `seq_idx` scans.
In IEEE-754, `{+Inf, -Inf, NaN}` is closed under `+` and `*` with any finite number
(including `0 * (±Inf) = NaN`), so `.nan` models any non-finite floating-point payload,
while `.fin` carries exact integer arithmetic without rounding or finite overflow. -/
namespace SynHalo.ZeroSafeIsolation

inductive IEEEVal (α : Type) where
  | fin (v : α)
  | nan
  deriving DecidableEq

def add [Add α] : IEEEVal α → IEEEVal α → IEEEVal α
  | .fin x, .fin y => .fin (x + y)
  | _, _ => .nan

def mul [Mul α] : IEEEVal α → IEEEVal α → IEEEVal α
  | .fin x, .fin y => .fin (x * y)
  | _, _ => .nan

def neg [Neg α] : IEEEVal α → IEEEVal α
  | .fin x => .fin (-x)
  | .nan => .nan

def select (cond : Bool) (a b : IEEEVal α) := if cond then a else b

@[simp] theorem add_nan [Add α] (x : IEEEVal α) : add x .nan = .nan := by cases x <;> rfl
@[simp] theorem nan_add [Add α] (x : IEEEVal α) : add .nan x = .nan := by cases x <;> rfl

theorem naive_mask_mul_leaks_nan :
    mul (if false then .fin (1 : Int) else .fin 0) .nan = .nan := rfl

abbrev TokenValues (n : Nat) := Fin n → IEEEVal Int

def maskedDot (mask : Fin n → Bool) (xs ys : TokenValues n) : IEEEVal Int :=
  (List.finRange n).foldr (fun i acc =>
    add (select (mask i) (mul (xs i) (ys i)) (.fin 0)) acc) (.fin 0)

theorem maskedDot_independent_of_masked_entries (mask : Fin n → Bool) (xs ys xs' ys' : TokenValues n)
    (agree : ∀ i, mask i = true → xs i = xs' i ∧ ys i = ys' i) :
    maskedDot mask xs ys = maskedDot mask xs' ys' := by
  unfold maskedDot
  congr 1
  funext i acc
  cases h : mask i with
  | false => rfl
  | true => simp [select, (agree i h).1, (agree i h).2]

theorem maskedDot_finite_when_active_finite (mask : Fin n → Bool) (xs ys : TokenValues n)
    (finite : ∀ i, mask i = true → xs i ≠ .nan ∧ ys i ≠ .nan) : maskedDot mask xs ys ≠ .nan := by
  unfold maskedDot
  induction List.finRange n with
  | nil => simp
  | cons i rest ih =>
    simp only [List.foldr_cons]
    generalize List.foldr _ _ rest = acc at ih ⊢
    cases acc with
    | nan => exact False.elim (ih rfl)
    | fin v =>
      cases h : mask i with
      | false => simp [select, add]
      | true =>
        obtain ⟨hx, hy⟩ := finite i h
        cases ex : xs i <;> cases ey : ys i <;> simp_all [select, mul, add]

/-- Exact finiteness biconditional: `maskedDot` neither leaks masked-out non-finite payloads
nor silently swallows an active non-finite operand. -/
theorem maskedDot_ne_nan_iff (mask : Fin n → Bool) (xs ys : TokenValues n) :
    maskedDot mask xs ys ≠ .nan ↔ ∀ i, mask i = true → xs i ≠ .nan ∧ ys i ≠ .nan := by
  unfold maskedDot
  have hList (l : List (Fin n)) :
      l.foldr (fun i acc => add (select (mask i) (mul (xs i) (ys i)) (.fin 0)) acc) (.fin 0) ≠ .nan ↔
      ∀ i ∈ l, mask i = true → xs i ≠ .nan ∧ ys i ≠ .nan := by
    induction l with
    | nil => simp
    | cons i rest ih =>
      simp only [List.foldr_cons, List.mem_cons, forall_eq_or_imp]
      generalize rest.foldr (fun i acc => add (select (mask i) (mul (xs i) (ys i)) (.fin 0)) acc) (.fin 0) = r at ih ⊢
      cases hm : mask i with
      | false =>
        have hadd : add (select false (mul (xs i) (ys i)) (.fin 0)) r = r := by
          cases r <;> simp [select, add]
        rw [hadd, ih]
        simp
      | true =>
        simp only [select, ↓reduceIte, true_implies]
        cases hx : xs i <;> cases hy : ys i <;> cases hr : r <;> simp_all [mul, add]
  simpa [List.mem_finRange] using hList (List.finRange n)

/-- Sanitize non-finite entries to zero before hardware GEMM (`_masked_values_bmm` and `_weighted_values`). -/
def cleanVal : IEEEVal Int → IEEEVal Int
  | .fin v => .fin v
  | .nan => .fin 0

def unmaskedDot (ws ys : TokenValues n) : IEEEVal Int :=
  (List.finRange n).foldr (fun i acc => add (mul (ws i) (ys i)) acc) (.fin 0)

/-- Hardware GEMM clean-multiply-poison (`sdpa_flex_sliding._masked_values_bmm` and
`wide_head_attention._weighted_values`): clean non-finite `ys` to `0`, run an unmasked dot against
pre-masked `ws`, and restore `.nan` iff an active edge touches a non-finite `ys` entry. -/
def cleanDotPoison (mask : Fin n → Bool) (ws ys : TokenValues n) : IEEEVal Int :=
  let dot := unmaskedDot ws (fun i => cleanVal (ys i))
  let invalid := (List.finRange n).any (fun i => mask i && decide (ys i = .nan))
  if invalid then .nan else dot

private theorem fold_clean_eq_fold_masked (l : List (Fin n)) (mask : Fin n → Bool) (ws ys : TokenValues n)
    (hZero : ∀ i, mask i = false → ws i = .fin 0) :
    (if l.any (fun i => mask i && decide (ys i = .nan)) then .nan
     else l.foldr (fun i acc => add (mul (ws i) (cleanVal (ys i))) acc) (.fin 0)) =
    l.foldr (fun i acc => add (select (mask i) (mul (ws i) (ys i)) (.fin 0)) acc) (.fin 0) := by
  induction l with
  | nil => simp
  | cons i rest ih =>
    simp only [List.any_cons, List.foldr_cons]
    generalize rest.foldr (fun j acc => add (mul (ws j) (cleanVal (ys j))) acc) (.fin 0) = r1 at ih ⊢
    generalize rest.foldr (fun j acc => add (select (mask j) (mul (ws j) (ys j)) (.fin 0)) acc) (.fin 0) = r2 at ih ⊢
    by_cases hm : mask i = true
    · simp only [hm, Bool.true_and, select, ↓reduceIte]
      cases hy : ys i with
      | nan =>
        simp only [decide_true, Bool.true_or, ↓reduceIte]
        cases ws i <;> cases r2 <;> rfl
      | fin v =>
        have hne : decide (IEEEVal.fin v = .nan) = false := rfl
        simp only [hne, Bool.false_or]
        cases hAny : rest.any (fun j => mask j && decide (ys j = .nan)) with
        | true =>
          simp only [hAny, ↓reduceIte] at ih ⊢
          subst ih; cases ws i <;> rfl
        | false =>
          simp only [hAny, Bool.false_eq_true, ↓reduceIte] at ih ⊢
          rw [ih, cleanVal]
    · have hmf : mask i = false := Bool.eq_false_iff.mpr hm
      have hw := hZero i hmf
      simp only [hmf, Bool.false_and, Bool.false_or, hw, select, Bool.false_eq_true, ↓reduceIte]
      cases hAny : rest.any (fun j => mask j && decide (ys j = .nan)) with
      | true =>
        simp only [hAny, ↓reduceIte] at ih ⊢
        subst ih; rfl
      | false =>
        simp only [hAny, Bool.false_eq_true, ↓reduceIte] at ih ⊢
        rw [ih]; cases r2 <;> cases ys i <;> simp [cleanVal, mul, add]

/-- When forbidden weights are pre-zeroed (`probs.masked_fill(~allowed, 0.0)` / `tl.where(allowed, p, 0.0)`),
clean-multiply-poison GEMM equals elementwise `maskedDot` on all finite and non-finite inputs. -/
theorem cleanDotPoison_eq_maskedDot (mask : Fin n → Bool) (ws ys : TokenValues n)
    (hZero : ∀ i, mask i = false → ws i = .fin 0) :
    cleanDotPoison mask ws ys = maskedDot mask ws ys :=
  fold_clean_eq_fold_masked (List.finRange n) mask ws ys hZero

/-- Pre-zeroing forbidden weights is load-bearing: an uncleaned `.nan` weight on a masked-out index
leaks through `cleanDotPoison` even when `ys` is finite zero. -/
theorem cleanDotPoison_requires_zeroed_weights :
    cleanDotPoison (n := 1) (fun _ => false) (fun _ => .nan) (fun _ => .fin 0) = .nan ∧
    maskedDot (n := 1) (fun _ => false) (fun _ => .nan) (fun _ => .fin 0) = .fin 0 := by
  decide

def isNonZero : IEEEVal Int → Bool
  | .fin 0 => false
  | _ => true

def safeWeightedGrad (gradOut act : TokenValues n) := maskedDot (fun i => isNonZero (gradOut i)) gradOut act

/-- Only target activations must agree. Off-document activations may be arbitrary,
including NaN, so the same statement covers poisoning any subset of tokens. -/
theorem shared_weight_grad_doc_isolation (doc : Fin n → Nat) (dStar : Nat)
    (gradOut act act' : TokenValues n) (vanish : ∀ i, doc i ≠ dStar → gradOut i = .fin 0)
    (agree : ∀ i, doc i = dStar → act' i = act i) :
    safeWeightedGrad gradOut act' = safeWeightedGrad gradOut act ∧
    ((∀ i, doc i = dStar → gradOut i ≠ .nan ∧ act i ≠ .nan) → safeWeightedGrad gradOut act' ≠ .nan) := by
  have target (i) (h : isNonZero (gradOut i) = true) : doc i = dStar := by
    by_cases hd : doc i = dStar
    · exact hd
    · simp [vanish i hd, isNonZero] at h
  constructor
  · apply maskedDot_independent_of_masked_entries
    exact fun i h => ⟨rfl, agree i (target i h)⟩
  · intro finite
    apply maskedDot_finite_when_active_finite
    intro i h
    have hd := target i h
    simpa [agree i hd] using finite i hd

/-- Lagged short-convolution weight gradient (`inkling2._ZeroSafeWeightedSum` + `reach` mask and
`short_conv._static_short_conv_bwd_kernel` / `_dynamic_short_conv_bwd_kernel`): intersects
`isNonZero (gradOut t)` with `lag ≤ pos t` so active tokens near a document start never read
a previous document's activation at `t - lag`. -/
def laggedWeightGrad (pos : Fin n → Nat) (lag : Nat) (gradOut act : TokenValues n) : IEEEVal Int :=
  maskedDot
    (fun t => decide (lag ≤ t.val ∧ lag ≤ pos t) && isNonZero (gradOut t))
    gradOut
    (fun t => if _h : lag ≤ t.val then act ⟨t.val - lag, Nat.lt_of_le_of_lt (Nat.sub_le ..) t.isLt⟩ else .fin 0)

theorem lagged_weight_grad_doc_isolation (doc pos : Fin n → Nat) (dStar lag : Nat)
    (hReach : ∀ (t : Fin n), lag ≤ t.val → lag ≤ pos t →
      doc ⟨t.val - lag, Nat.lt_of_le_of_lt (Nat.sub_le ..) t.isLt⟩ = doc t)
    (gradOut act act' : TokenValues n)
    (vanish : ∀ t, doc t ≠ dStar → gradOut t = .fin 0)
    (agree : ∀ t, doc t = dStar → act' t = act t) :
    laggedWeightGrad pos lag gradOut act' = laggedWeightGrad pos lag gradOut act ∧
    ((∀ t, doc t = dStar → gradOut t ≠ .nan ∧ act t ≠ .nan) →
      laggedWeightGrad pos lag gradOut act' ≠ .nan) := by
  have target (t : Fin n)
      (hm : (decide (lag ≤ t.val ∧ lag ≤ pos t) && isNonZero (gradOut t)) = true) :
      ∃ (hLag : lag ≤ t.val), doc t = dStar ∧
        doc ⟨t.val - lag, Nat.lt_of_le_of_lt (Nat.sub_le ..) t.isLt⟩ = dStar := by
    obtain ⟨hLagPos, hNz⟩ := Bool.and_eq_true_iff.mp hm
    obtain ⟨hLag, hPos⟩ := of_decide_eq_true hLagPos
    have hDocT : doc t = dStar := by
      by_cases hd : doc t = dStar
      · exact hd
      · simp [vanish t hd, isNonZero] at hNz
    exact ⟨hLag, hDocT, (hReach t hLag hPos).trans hDocT⟩
  constructor
  · apply maskedDot_independent_of_masked_entries
    intro t hm
    obtain ⟨hLag, _, hDocSrc⟩ := target t hm
    exact ⟨rfl, by simp [hLag, agree _ hDocSrc]⟩
  · intro finite
    apply maskedDot_finite_when_active_finite
    intro t hm
    obtain ⟨hLag, hDocT, hDocSrc⟩ := target t hm
    refine ⟨(finite t hDocT).1, ?_⟩
    simp only [hLag, ↓reduceDIte, agree _ hDocSrc]
    exact (finite _ hDocSrc).2

/-- Without the `lag ≤ pos t` reach guard, `isNonZero (gradOut t)` alone leaks `.nan` from token `0`
(previous document) into token `1` (`pos 1 = 0`, start of target document) at `lag = 1`. -/
theorem unguarded_lagged_grad_leaks_cross_doc_nan :
    let gradOut : TokenValues 2 := fun i => if i.val = 0 then .fin 0 else .fin 1
    let act     : TokenValues 2 := fun i => if i.val = 0 then .nan else .fin 7
    let pos     : Fin 2 → Nat   := fun _ => 0
    maskedDot (fun t => decide (1 ≤ t.val) && isNonZero (gradOut t)) gradOut
      (fun t => if _h : 1 ≤ t.val then act ⟨t.val - 1, by omega⟩ else .fin 0) = .nan ∧
    laggedWeightGrad pos 1 gradOut act = .fin 0 := by
  decide

def halfActive (h : TokenValues d) := (List.finRange d).any (fun k => isNonZero (h k))
def fullActive (go0 go1 : TokenValues d) := halfActive go0 || halfActive go1

theorem wide_attn_full_width_activity_symmetric (go0 go1 : TokenValues d) :
    fullActive go0 go1 = fullActive go1 go0 := Bool.or_comm ..

/-- A width-two example: the only nonzero lane lies in the first half. -/
theorem single_half_activity_counterexample :
    halfActive (d := 1) (fun _ => .fin 1) ≠ halfActive (d := 1) (fun _ => .fin 0) := by decide

/-- Since `isNonZero .nan = true`, `fullActive go0 go1 = false` holds iff every lane in both width
halves is finite zero (never `.nan` and never nonzero). -/
theorem fullActive_false_iff (go0 go1 : TokenValues d) :
    fullActive go0 go1 = false ↔ (∀ k, go0 k = .fin 0) ∧ (∀ k, go1 k = .fin 0) := by
  simp only [fullActive, halfActive, Bool.or_eq_false_iff, List.any_eq_false, List.mem_finRange, forall_const]
  have hz (x : IEEEVal Int) : (isNonZero x = false) ↔ x = .fin 0 := by
    cases x with
    | nan => simp [isNonZero]
    | fin v => by_cases hv : v = 0 <;> simp [hv, isNonZero]
  simp [hz]

/-- Split-D score-gradient dot (`wide_head_attention._scores(go0, go1, v0, v1, 1.0)`). -/
def splitDot (x0 x1 y0 y1 : TokenValues d) : IEEEVal Int :=
  add (unmaskedDot x0 y0) (unmaskedDot x1 y1)

private theorem unmaskedDot_zero_left (xs ys : TokenValues d)
    (hx : ∀ k, xs k = .fin 0) (hy : ∀ k, ys k ≠ .nan) :
    unmaskedDot xs ys = .fin 0 := by
  unfold unmaskedDot
  induction List.finRange d with
  | nil => rfl
  | cons k rest ih =>
    simp only [List.foldr_cons, ih, hx k]
    cases h : ys k with
    | fin v => simp [mul, add]
    | nan => exact False.elim (hy k h)

/-- Skipping a query tile when `fullActive go0 go1 = false` is exact across both width halves. -/
theorem splitDot_zero_of_fullActive_false (go0 go1 v0 v1 : TokenValues d)
    (hInactive : fullActive go0 go1 = false)
    (hFin : ∀ k, v0 k ≠ .nan ∧ v1 k ≠ .nan) :
    splitDot go0 go1 v0 v1 = .fin 0 := by
  obtain ⟨h0, h1⟩ := (fullActive_false_iff go0 go1).mp hInactive
  simp [splitDot, unmaskedDot_zero_left go0 v0 h0 (fun k => (hFin k).1),
    unmaskedDot_zero_left go1 v1 h1 (fun k => (hFin k).2), add]

/-- Gating `program_id(2) == 1` on `halfActive go1` alone would skip a query whose first-half
gradient `go0` induces a nonzero `splitDot` contribution to upper-half `dK` and `dQ`. -/
theorem halfActive_skip_drops_nonzero_split_grad :
    let go0 : TokenValues 1 := fun _ => .fin 1
    let go1 : TokenValues 1 := fun _ => .fin 0
    let v0  : TokenValues 1 := fun _ => .fin 3
    let v1  : TokenValues 1 := fun _ => .fin 5
    halfActive go1 = false ∧ splitDot go0 go1 v0 v1 = .fin 3 := by
  decide

/-- Segmented scan operator (`mamba2_ssd._segmented_add`): resets accumulation across run changes
without evaluating `left + right` across distinct runs. -/
def segmentedAdd (a b : IEEEVal Int × Int) : IEEEVal Int × Int :=
  (select (a.2 == b.2) (add a.1 b.1) b.1, b.2)

/-- Under monotone run ordinals (`run = cumsum(change)` in `mamba2_ssd._chunk_cumsum`),
`segmentedAdd` is associative even in the presence of `.nan` payloads, making `tl.associative_scan` valid. -/
theorem segmentedAdd_assoc_of_monotone (x1 x2 x3 : IEEEVal Int) (r1 r2 r3 : Int)
    (hMono : r1 ≤ r2 ∧ r2 ≤ r3) :
    segmentedAdd (segmentedAdd (x1, r1) (x2, r2)) (x3, r3) =
    segmentedAdd (x1, r1) (segmentedAdd (x2, r2) (x3, r3)) := by
  unfold segmentedAdd select
  by_cases h12 : r1 = r2 <;> by_cases h23 : r2 = r3
  · subst h12; subst h23
    simp only [BEq.rfl, ↓reduceIte]
    cases x1 <;> cases x2 <;> cases x3 <;> simp [add, Int.add_assoc]
  · subst h12
    simp [beq_false_of_ne h23]
  · subst h23
    simp [beq_false_of_ne h12]
  · have h13 : r1 ≠ r3 := by omega
    simp [beq_false_of_ne h23, beq_false_of_ne h13]

/-- Passing raw non-monotone document IDs (such as `seq_idx = [0, 1, 0]`) instead of monotone
transition ordinals violates `segmentedAdd` associativity. -/
theorem segmentedAdd_not_assoc_without_monotone :
    segmentedAdd (segmentedAdd (.fin 1, 0) (.fin 2, 1)) (.fin 3, 0) ≠
    segmentedAdd (.fin 1, 0) (segmentedAdd (.fin 2, 1) (.fin 3, 0)) := by
  decide

/-- Zero-safe inter-chunk state recurrence (`mamba2_ssd._state_passing` and `_state_passing_bwd`):
`tl.where(alpha != 0.0, alpha * state + update, update)`. -/
def passState (alpha state update : IEEEVal Int) : IEEEVal Int :=
  select (isNonZero alpha) (add (mul alpha state) update) update

/-- At any `seq_idx` document boundary (`alpha = .fin 0`), `passState` hard-resets to `update`
without multiplying `0 * state`, isolating subsequent (and backward prior) chunks from `.nan` states. -/
theorem passState_resets_nan_on_boundary (state update : IEEEVal Int) :
    passState (.fin 0) state update = update := rfl

#print axioms naive_mask_mul_leaks_nan
#print axioms maskedDot_independent_of_masked_entries
#print axioms maskedDot_finite_when_active_finite
#print axioms maskedDot_ne_nan_iff
#print axioms cleanDotPoison_eq_maskedDot
#print axioms cleanDotPoison_requires_zeroed_weights
#print axioms shared_weight_grad_doc_isolation
#print axioms lagged_weight_grad_doc_isolation
#print axioms unguarded_lagged_grad_leaks_cross_doc_nan
#print axioms wide_attn_full_width_activity_symmetric
#print axioms single_half_activity_counterexample
#print axioms fullActive_false_iff
#print axioms splitDot_zero_of_fullActive_false
#print axioms halfActive_skip_drops_nonzero_split_grad
#print axioms segmentedAdd_assoc_of_monotone
#print axioms segmentedAdd_not_assoc_without_monotone
#print axioms passState_resets_nan_on_boundary

end SynHalo.ZeroSafeIsolation
