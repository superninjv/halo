import Std

/-! Formal verification of the `2^stateBits`-state shift-register Viterbi encoder
(instantiated at `STATE_BITS = 8` / `256` states) and guarded monotonic Fisher Viterbi
re-snapping (non-increasing total row error and zero spurious flips at zero error). -/
namespace SynHalo.ViterbiMonotonic

abbrev STATE_BITS : Nat := 8
abbrev NUM_STATES : Nat := 2 ^ STATE_BITS

/-- Number of trellis states `2 ^ stateBits`. -/
def numStates (stateBits : Nat) : Nat := 2 ^ stateBits

/-- Predecessor state `(s >>> 1) ||| (top <<< (stateBits - 1))` reaching `s` from branch `top ∈ {0, 1}`. -/
def predState (stateBits s top : Nat) : Nat :=
  (s >>> 1) ||| (top <<< (stateBits - 1))

/-- `(stateBits + 1)`-bit transition window `s ||| (top <<< stateBits)` emitted on branch `top` into `s`. -/
def transWindow (stateBits s top : Nat) : Nat :=
  s ||| (top <<< stateBits)

/-- Forward shift-register state transition `((prev <<< 1) ||| bit) % (2 ^ stateBits)`. -/
def nextState (stateBits prev bit : Nat) : Nat :=
  ((prev <<< 1) ||| bit) % (2 ^ stateBits)

private theorem testBit_lt_pow {x n i : Nat} (hx : x < 2 ^ n) (hi : n ≤ i) :
    x.testBit i = false :=
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by omega) hi))

theorem nextState_lt (stateBits prev bit : Nat) :
    nextState stateBits prev bit < 2 ^ stateBits :=
  Nat.mod_lt _ (Nat.two_pow_pos stateBits)

theorem predState_lt (stateBits s top : Nat) (hsb : 1 ≤ stateBits)
    (hs : s < 2 ^ stateBits) (htop : top < 2) :
    predState stateBits s top < 2 ^ stateBits := by
  unfold predState
  apply Nat.or_lt_two_pow
  · rw [Nat.shiftRight_eq_div_pow]
    exact Nat.lt_of_le_of_lt (Nat.div_le_self s 2) hs
  · rw [Nat.shiftLeft_eq]
    have hpow : 2 ^ stateBits = 2 * 2 ^ (stateBits - 1) := by
      conv => lhs; rw [show stateBits = 1 + (stateBits - 1) by omega, Nat.pow_add]
    rw [hpow]
    exact Nat.mul_lt_mul_of_pos_right htop (Nat.two_pow_pos (stateBits - 1))

/-- Shifting bit `s % 2` into `predState stateBits s top` lands back in `s`. -/
theorem nextState_predState (stateBits s top : Nat) (hsb : 1 ≤ stateBits)
    (hs : s < 2 ^ stateBits) (_htop : top < 2) :
    nextState stateBits (predState stateBits s top) (s % 2) = s := by
  unfold nextState predState
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_mod_two_pow, Nat.testBit_or, Nat.testBit_shiftLeft,
      Nat.testBit_or, Nat.testBit_shiftRight, Nat.testBit_shiftLeft]
  have hsmod : (s % 2).testBit i = (decide (i < 1) && s.testBit i) := by
    simpa using Nat.testBit_mod_two_pow s 1 i
  rw [hsmod]
  by_cases hi0 : i = 0
  · subst hi0
    have hpos : 0 < stateBits := by omega
    simp [hpos]
  · by_cases hik : i < stateBits
    · have hge1 : i ≥ 1 := by omega
      have hnlt1 : ¬ (i < 1) := by omega
      have hnge : ¬ (i - 1 ≥ stateBits - 1) := by omega
      have hidx : 1 + (i - 1) = i := by omega
      simp [hik, hge1, hnlt1, hnge, hidx]
    · have hshi : s.testBit i = false := testBit_lt_pow hs (by omega)
      simp [hik, hshi]

private theorem shift_predState_eq_transWindow (stateBits s top : Nat) (hsb : 1 ≤ stateBits)
    (hs : s < 2 ^ stateBits) (_htop : top < 2) :
    (predState stateBits s top <<< 1) ||| (s % 2) = transWindow stateBits s top := by
  unfold predState transWindow
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_or, Nat.testBit_shiftRight,
      Nat.testBit_shiftLeft, Nat.testBit_or, Nat.testBit_shiftLeft]
  have hsmod : (s % 2).testBit i = (decide (i < 1) && s.testBit i) := by
    simpa using Nat.testBit_mod_two_pow s 1 i
  rw [hsmod]
  by_cases hi0 : i = 0
  · subst hi0
    have hn : ¬ (0 ≥ stateBits) := by omega
    simp [hn]
  · by_cases hik : i < stateBits
    · have hge1 : i ≥ 1 := by omega
      have hnlt1 : ¬ (i < 1) := by omega
      have hnge_top : ¬ (i - 1 ≥ stateBits - 1) := by omega
      have hnge_sb : ¬ (i ≥ stateBits) := by omega
      have hidx : 1 + (i - 1) = i := by omega
      simp [hge1, hnlt1, hnge_top, hnge_sb, hidx]
    · have hge1 : i ≥ 1 := by omega
      have hnlt1 : ¬ (i < 1) := by omega
      have hge_top : i - 1 ≥ stateBits - 1 := by omega
      have hge_sb : i ≥ stateBits := by omega
      have hshi : s.testBit i = false := testBit_lt_pow hs (by omega)
      have hidx : 1 + (i - 1) = i := by omega
      have hsub : i - 1 - (stateBits - 1) = i - stateBits := by omega
      simp [hge1, hnlt1, hge_top, hge_sb, hidx, hshi, hsub]

private theorem predState_nextState (stateBits prev bit : Nat) (hsb : 1 ≤ stateBits)
    (hprev : prev < 2 ^ stateBits) (_hbit : bit < 2) :
    predState stateBits (nextState stateBits prev bit) (prev >>> (stateBits - 1)) = prev := by
  unfold predState nextState
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.testBit_shiftRight, Nat.testBit_mod_two_pow,
      Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases hik1 : i < stateBits - 1
  · have hlt : 1 + i < stateBits := by omega
    have hge1 : 1 + i ≥ 1 := by omega
    have hbit_hi : bit.testBit (1 + i) = false := testBit_lt_pow _hbit (by omega)
    have hnge : ¬ (i ≥ stateBits - 1) := by omega
    have hsub : 1 + i - 1 = i := by omega
    simp [hlt, hge1, hbit_hi, hnge, hsub]
  · by_cases hik : i < stateBits
    · have hnl : ¬ (1 + i < stateBits) := by omega
      have hge : i ≥ stateBits - 1 := by omega
      have hidx : stateBits - 1 + (i - (stateBits - 1)) = i := by omega
      simp [hnl, hge, hidx]
    · have hnl : ¬ (1 + i < stateBits) := by omega
      have hge : i ≥ stateBits - 1 := by omega
      have hidx : stateBits - 1 + (i - (stateBits - 1)) = i := by omega
      have hphi : prev.testBit i = false := testBit_lt_pow hprev (by omega)
      simp [hnl, hge, hidx, hphi]

private theorem transWindow_nextState (stateBits prev bit : Nat) (hsb : 1 ≤ stateBits)
    (hprev : prev < 2 ^ stateBits) (hbit : bit < 2) :
    transWindow stateBits (nextState stateBits prev bit) (prev >>> (stateBits - 1)) =
      (prev <<< 1) ||| bit := by
  unfold transWindow nextState
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.testBit_mod_two_pow, Nat.testBit_or, Nat.testBit_shiftLeft,
      Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases hik : i < stateBits
  · have hnge : ¬ (i ≥ stateBits) := by omega
    simp [hik, hnge]
  · by_cases hieq : i = stateBits
    · rw [hieq]
      have hbit_hi : bit.testBit stateBits = false := testBit_lt_pow hbit (by omega)
      simp [hsb, hbit_hi]
    · have hge : i ≥ stateBits := by omega
      have hge1 : i ≥ 1 := by omega
      have hp1 : prev.testBit (stateBits - 1 + (i - stateBits)) = false :=
        testBit_lt_pow hprev (by omega)
      have hp2 : prev.testBit (i - 1) = false :=
        testBit_lt_pow hprev (by omega)
      have hb : bit.testBit i = false := testBit_lt_pow hbit (by omega)
      simp [hik, hge, hge1, hp1, hp2, hb]

private theorem msb_lt_two (stateBits prev : Nat) (hsb : 1 ≤ stateBits) (hprev : prev < 2 ^ stateBits) :
    prev >>> (stateBits - 1) < 2 := by
  rw [Nat.shiftRight_eq_div_pow]
  have hpow : 2 ^ stateBits = 2 ^ (stateBits - 1) * 2 := by
    conv => lhs; rw [show stateBits = (stateBits - 1) + 1 by omega, Nat.pow_add]
  exact Nat.div_lt_of_lt_mul (by omega)

/-- A trellis path starting in `start` and shifting `bits` sequentially. -/
structure TrellisPath where
  start : Nat
  bits : List Nat
  deriving DecidableEq, Repr

/-- Final state reached after shifting `bits` from `s`. -/
def endState (stateBits : Nat) : Nat → List Nat → Nat
  | s, [] => s
  | s, b :: bs => endState stateBits (nextState stateBits s b) bs

@[simp] theorem endState_append_singleton (stateBits s : Nat) (bs : List Nat) (b : Nat) :
    endState stateBits s (bs ++ [b]) = nextState stateBits (endState stateBits s bs) b := by
  induction bs generalizing s with
  | nil => rfl
  | cons x xs ih => exact ih (nextState stateBits s x)

theorem endState_lt (stateBits s : Nat) (bs : List Nat) (hs : s < 2 ^ stateBits) :
    endState stateBits s bs < 2 ^ stateBits := by
  induction bs generalizing s with
  | nil => exact hs
  | cons b rest ih => exact ih (nextState stateBits s b) (nextState_lt stateBits s b)

/-- Validity of a `T`-step trellis path ending in state `s`. -/
def ValidPath (stateBits T s : Nat) (p : TrellisPath) : Prop :=
  p.start < 2 ^ stateBits ∧
  p.bits.length = T ∧
  (∀ b ∈ p.bits, b < 2) ∧
  endState stateBits p.start p.bits = s

/-- Exact cumulative emission cost starting from step index `t` and state `s`. -/
def pathCostFrom (stateBits : Nat) (emit : Nat → Nat → Nat) : Nat → Nat → List Nat → Nat
  | _, _, [] => 0
  | t, s, b :: bs =>
    emit t ((s <<< 1) ||| b) + pathCostFrom stateBits emit (t + 1) (nextState stateBits s b) bs

/-- Exact path cost of `p` from step `0`. -/
def pathCost (stateBits : Nat) (emit : Nat → Nat → Nat) (p : TrellisPath) : Nat :=
  pathCostFrom stateBits emit 0 p.start p.bits

theorem pathCostFrom_append_singleton (stateBits : Nat) (emit : Nat → Nat → Nat)
    (t s : Nat) (bs : List Nat) (b : Nat) :
    pathCostFrom stateBits emit t s (bs ++ [b]) =
      pathCostFrom stateBits emit t s bs +
        emit (t + bs.length) ((endState stateBits s bs <<< 1) ||| b) := by
  induction bs generalizing t s with
  | nil => simp [pathCostFrom, endState]
  | cons x xs ih =>
    simp only [List.cons_append, pathCostFrom, List.length_cons, endState]
    rw [ih (t + 1) (nextState stateBits s x)]
    have ht : t + 1 + xs.length = t + (xs.length + 1) := by omega
    rw [ht, Nat.add_assoc]

/-- Forward Viterbi dynamic programming minimum cost to reach state `s` after `T` steps. -/
def viterbiCost (stateBits : Nat) (emit : Nat → Nat → Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | t + 1, s =>
    let c0 := viterbiCost stateBits emit t (predState stateBits s 0) + emit t (transWindow stateBits s 0)
    let c1 := viterbiCost stateBits emit t (predState stateBits s 1) + emit t (transWindow stateBits s 1)
    min c0 c1

/-- Winning predecessor MSB (`1` iff `top = 1` strictly beats `top = 0`, matching `through[:, 1] < through[:, 0]`). -/
def viterbiTop (stateBits : Nat) (emit : Nat → Nat → Nat) (t s : Nat) : Nat :=
  let c0 := viterbiCost stateBits emit t (predState stateBits s 0) + emit t (transWindow stateBits s 0)
  let c1 := viterbiCost stateBits emit t (predState stateBits s 1) + emit t (transWindow stateBits s 1)
  if c1 < c0 then 1 else 0

theorem viterbiTop_lt_two (stateBits : Nat) (emit : Nat → Nat → Nat) (t s : Nat) :
    viterbiTop stateBits emit t s < 2 := by
  dsimp [viterbiTop]
  split <;> omega

/-- Viterbi backward traceback reconstructing an optimal `T`-step path ending in `s`. -/
def viterbiPath (stateBits : Nat) (emit : Nat → Nat → Nat) : Nat → Nat → TrellisPath
  | 0, s => { start := s, bits := [] }
  | t + 1, s =>
    let top := viterbiTop stateBits emit t s
    let pref := viterbiPath stateBits emit t (predState stateBits s top)
    { start := pref.start, bits := pref.bits ++ [s % 2] }

private theorem list_snoc_of_succ_len {α : Type} :
    ∀ (xs : List α) (n : Nat), xs.length = n + 1 → ∃ ys y, xs = ys ++ [y] ∧ ys.length = n
  | [], _, h => by simp at h
  | [x], 0, _ => ⟨[], x, rfl, rfl⟩
  | [x], n + 1, h => by simp at h
  | x :: y :: rest, n + 1, h => by
    have hlen : (y :: rest).length = n + 1 := by simpa using h
    obtain ⟨ys, z, heq, hy⟩ := list_snoc_of_succ_len (y :: rest) n hlen
    exact ⟨x :: ys, z, by simp [heq], by simp [hy]⟩

/-- Bellman Optimality (Lower Bound): `viterbiCost` is `≤` the cost of every valid `T`-step path ending in `s`. -/
theorem viterbiCost_le_any_path (stateBits : Nat) (hsb : 1 ≤ stateBits)
    (emit : Nat → Nat → Nat) (T s : Nat) (p : TrellisPath)
    (hvalid : ValidPath stateBits T s p) :
    viterbiCost stateBits emit T s ≤ pathCost stateBits emit p := by
  induction T generalizing s p with
  | zero =>
    simp [viterbiCost]
  | succ t ih =>
    rcases hvalid with ⟨hstart, hlen, hbits, hend⟩
    obtain ⟨bs, b, hbs_eq, hbs_len⟩ := list_snoc_of_succ_len p.bits t hlen
    have hb_lt : b < 2 := hbits b (by rw [hbs_eq]; simp)
    have hbs_lt : ∀ x ∈ bs, x < 2 := fun x hx => hbits x (by rw [hbs_eq]; simp [hx])
    let prev := endState stateBits p.start bs
    have hprev_lt : prev < 2 ^ stateBits := endState_lt stateBits p.start bs hstart
    have hs_eq : nextState stateBits prev b = s := by
      simpa [hbs_eq, prev] using hend
    let top := prev >>> (stateBits - 1)
    have htop_lt : top < 2 := msb_lt_two stateBits prev hsb hprev_lt
    have hpred : predState stateBits s top = prev := by
      rw [← hs_eq]
      exact predState_nextState stateBits prev b hsb hprev_lt hb_lt
    have hwin : transWindow stateBits s top = (prev <<< 1) ||| b := by
      rw [← hs_eq]
      exact transWindow_nextState stateBits prev b hsb hprev_lt hb_lt
    have hp_pref_valid : ValidPath stateBits t (predState stateBits s top) ⟨p.start, bs⟩ :=
      ⟨hstart, hbs_len, hbs_lt, hpred.symm⟩
    have hrec := ih (predState stateBits s top) ⟨p.start, bs⟩ hp_pref_valid
    have hcost_decomp :
        pathCost stateBits emit p =
          pathCost stateBits emit ⟨p.start, bs⟩ + emit t ((prev <<< 1) ||| b) := by
      unfold pathCost
      rw [hbs_eq, pathCostFrom_append_singleton, hbs_len]
      simp [prev]
    rw [hcost_decomp, ← hwin]
    unfold viterbiCost
    match top, htop_lt with
    | 0, _ =>
      exact Nat.le_trans (Nat.min_le_left _ _) (Nat.add_le_add_right hrec _)
    | 1, _ =>
      exact Nat.le_trans (Nat.min_le_right _ _) (Nat.add_le_add_right hrec _)

/-- Bellman Optimality (Validity): backward traceback produces a valid `T`-step path ending in `s`. -/
theorem viterbiPath_valid (stateBits : Nat) (hsb : 1 ≤ stateBits)
    (emit : Nat → Nat → Nat) (T s : Nat) (hs : s < 2 ^ stateBits) :
    ValidPath stateBits T s (viterbiPath stateBits emit T s) := by
  induction T generalizing s with
  | zero =>
    unfold ValidPath viterbiPath
    exact ⟨hs, rfl, (fun _ hb => nomatch hb), rfl⟩
  | succ t ih =>
    simp only [viterbiPath]
    let top := viterbiTop stateBits emit t s
    have htop : top < 2 := viterbiTop_lt_two stateBits emit t s
    have hpred_lt : predState stateBits s top < 2 ^ stateBits :=
      predState_lt stateBits s top hsb hs htop
    rcases ih (predState stateBits s top) hpred_lt with ⟨hstart, hlen, hbits, hend⟩
    refine ⟨hstart, ?_, ?_, ?_⟩
    · simp only [List.length_append, List.length_singleton]
      exact congrArg (· + 1) hlen
    · intro b hb
      rcases List.mem_append.mp hb with hb_pref | hb_last
      · exact hbits b hb_pref
      · simp at hb_last
        subst hb_last
        exact Nat.mod_lt s (by omega)
    · rw [endState_append_singleton, hend]
      exact nextState_predState stateBits s top hsb hs htop

/-- Bellman Optimality (Tightness): the traced-back path achieves exact cost `viterbiCost`. -/
theorem viterbiPath_cost_eq (stateBits : Nat) (hsb : 1 ≤ stateBits)
    (emit : Nat → Nat → Nat) (T s : Nat) (hs : s < 2 ^ stateBits) :
    pathCost stateBits emit (viterbiPath stateBits emit T s) = viterbiCost stateBits emit T s := by
  induction T generalizing s with
  | zero =>
    rfl
  | succ t ih =>
    simp only [viterbiPath]
    let top := viterbiTop stateBits emit t s
    have htop : top < 2 := viterbiTop_lt_two stateBits emit t s
    have hpred_lt : predState stateBits s top < 2 ^ stateBits :=
      predState_lt stateBits s top hsb hs htop
    rcases viterbiPath_valid stateBits hsb emit t (predState stateBits s top) hpred_lt with
      ⟨_, hlen, _, hend⟩
    unfold pathCost
    dsimp only
    rw [pathCostFrom_append_singleton, hlen, hend]
    simp only [Nat.zero_add]
    rw [shift_predState_eq_transWindow stateBits s top hsb hs htop]
    have hrec := ih (predState stateBits s top) hpred_lt
    unfold pathCost at hrec
    rw [hrec]
    dsimp [top, viterbiTop, viterbiCost]
    split <;> omega

/-- Specialization of Bellman optimality at `STATE_BITS = 8` (`256` states). -/
theorem viterbi8_bellman_optimal (emit : Nat → Nat → Nat) (T s : Nat) (hs : s < NUM_STATES) :
    ValidPath STATE_BITS T s (viterbiPath STATE_BITS emit T s) ∧
    pathCost STATE_BITS emit (viterbiPath STATE_BITS emit T s) = viterbiCost STATE_BITS emit T s ∧
    ∀ p, ValidPath STATE_BITS T s p → viterbiCost STATE_BITS emit T s ≤ pathCost STATE_BITS emit p :=
  ⟨viterbiPath_valid STATE_BITS (by decide) emit T s hs,
   viterbiPath_cost_eq STATE_BITS (by decide) emit T s hs,
   fun p hp => viterbiCost_le_any_path STATE_BITS (by decide) emit T s p hp⟩

/-- Per-row guarded monotonic re-snap: accept `newCode` iff it strictly lowers `rowErr`. -/
def resnapRow {α : Type} (rowErr : α → Nat) (oldCode newCode : α) : α :=
  if rowErr newCode < rowErr oldCode then newCode else oldCode

/-- Batch guarded monotonic re-snap over `(oldCode, newCode)` row pairs. -/
def resnapRows {α : Type} (rowErr : α → Nat) (pairs : List (α × α)) : List α :=
  pairs.map (fun p => resnapRow rowErr p.1 p.2)

/-- Total row error summed across a list of row codes. -/
def totalErr {α : Type} (rowErr : α → Nat) (codes : List α) : Nat :=
  (codes.map rowErr).sum

theorem resnapRow_err_le {α : Type} (rowErr : α → Nat) (oldCode newCode : α) :
    rowErr (resnapRow rowErr oldCode newCode) ≤ rowErr oldCode := by
  unfold resnapRow
  split <;> omega

/-- Guarded re-snapping never increases total error across any batch of rows. -/
theorem resnapRows_totalErr_le {α : Type} (rowErr : α → Nat) (pairs : List (α × α)) :
    totalErr rowErr (resnapRows rowErr pairs) ≤ totalErr rowErr (pairs.map Prod.fst) := by
  induction pairs with
  | nil => simp [totalErr, resnapRows]
  | cons p rest ih =>
    simp only [resnapRows, totalErr, List.map_cons, List.sum_cons]
    exact Nat.add_le_add (resnapRow_err_le rowErr p.1 p.2) ih

/-- Step-0 zero-flip guarantee: a row with zero error never flips under `resnapRow`. -/
theorem resnapRow_zero_err_no_flip {α : Type} (rowErr : α → Nat) (oldCode newCode : α)
    (h0 : rowErr oldCode = 0) :
    resnapRow rowErr oldCode newCode = oldCode := by
  unfold resnapRow
  rw [h0]
  simp

/-- A missing initial state selects a free start, not an unreachable block. -/
def Respects (start : Option (Fin 256)) (p : TrellisPath) : Prop :=
  ∀ s, start = some s → p.start = s.val

private abbrev Entry := Nat × TrellisPath

private def cheaper : Option Entry → Option Entry → Option Entry
  | none, b => b
  | a, none => a
  | some a, some b => some (if b.1 < a.1 then b else a)

private def predecessor (s : Fin 256) (top : Fin 2) : Fin 256 :=
  ⟨predState 8 s top, predState_lt 8 s top (by decide) s.isLt top.isLt⟩

private def extend (emit : Nat → Nat → Nat) (t : Nat) (s : Fin 256) (top : Fin 2)
    (a : Entry) : Entry :=
  (a.1 + emit t (transWindow 8 s top), ⟨a.2.start, a.2.bits ++ [s.val % 2]⟩)

/-- Bellman table with persistent traceback witnesses. `none` is infinite cost;
    a tie between finite predecessors retains branch zero. -/
private def blockTable (start : Option (Fin 256)) (emit : Nat → Nat → Nat) :
    Nat → Fin 256 → Option Entry
  | 0, s => if start = none ∨ start = some s then some (0, ⟨s, []⟩) else none
  | t+1, s =>
    let via := fun top => (blockTable start emit t (predecessor s top)).map (extend emit t s top)
    cheaper (via 0) (via 1)

private def winningTop : Option Nat → Option Nat → Fin 2
  | none, some _ => 1
  | some a, some b => if b < a then 1 else 0
  | _, _ => 0

private def throughCost (prev : Fin 256 → Option Nat) (emit : Nat → Nat → Nat)
    (t : Nat) (s : Fin 256) (top : Fin 2) : Option Nat :=
  (prev (predecessor s top)).map (· + emit t (transWindow 8 s top))

/-- Cost-only Bellman recurrence. Addition preserves infinity and ties select top zero. -/
def blockDP (start : Option (Fin 256)) (emit : Nat → Nat → Nat) : Nat → Fin 256 → Option Nat
  | 0, s => if start = none ∨ start = some s then some 0 else none
  | t+1, s => let via := throughCost (blockDP start emit t) emit t s
              via (winningTop (via 0) (via 1))

private theorem picked_entry (via : Fin 2 → Option Entry) :
    cheaper (via 0) (via 1) = via (winningTop ((via 0).map Prod.fst) ((via 1).map Prod.fst)) := by
  cases a : via 0 <;> cases b : via 1 <;> simp [cheaper, winningTop, a, b]
  split <;> simp_all

private theorem table_cost (start emit t s) :
    (blockTable start emit t s).map Prod.fst = blockDP start emit t s := by
  induction t generalizing s with
  | zero => simp only [blockTable,blockDP]; split <;> rfl
  | succ t ih =>
    let via := fun k => (blockTable start emit t (predecessor s k)).map (extend emit t s k)
    have cost (k) : (via k).map Prod.fst = throughCost (blockDP start emit t) emit t s k := by
      unfold throughCost via; rw [← ih]; cases blockTable start emit t (predecessor s k) <;> rfl
    change (cheaper (via 0) (via 1)).map Prod.fst = _
    rw [picked_entry, cost, cost, cost]; rfl

private def traceTo (start : Option (Fin 256)) (emit : Nat → Nat → Nat) : Nat → Fin 256 → TrellisPath
  | 0, s => ⟨s, []⟩
  | t+1, s => let via := throughCost (blockDP start emit t) emit t s
              let top := winningTop (via 0) (via 1)
              let p := traceTo start emit t (predecessor s top)
              ⟨p.start, p.bits ++ [s.val % 2]⟩

private theorem trace_agrees {start emit t s a} (h : blockTable start emit t s = some a) :
    traceTo start emit t s = a.2 := by
  induction t generalizing s a with
  | zero => simp only [blockTable] at h; split at h <;> cases h; rfl
  | succ t ih =>
    let via := fun k => (blockTable start emit t (predecessor s k)).map (extend emit t s k)
    have cost (k) : (via k).map Prod.fst = throughCost (blockDP start emit t) emit t s k := by
      unfold throughCost via; rw [← table_cost]; cases blockTable start emit t (predecessor s k) <;> rfl
    change cheaper (via 0) (via 1) = some a at h
    rw [picked_entry, cost, cost] at h
    obtain ⟨p,hp,rfl⟩ := Option.map_eq_some_iff.mp h
    simp only [traceTo, ih hp, extend]

/-- `finRange` is ascending and `minOn` keeps the first tie. The default is never used
    for a block: shifting zero at every step always reaches some terminal state. -/
def firstMinState (cost : Fin 256 → Option Nat) : Fin 256 :=
  let finite := (List.finRange 256).filter (fun s => (cost s).isSome)
  if h : finite = [] then 0 else finite.minOn (fun s => (cost s).getD 0) h

def blockPath (start : Option (Fin 256)) (emit : Nat → Nat → Nat) (T : Nat) : TrellisPath :=
  traceTo start emit T (firstMinState (blockDP start emit T))

private theorem cheaper_mem {a b : Option Entry} : cheaper a b = a ∨ cheaper a b = b := by
  cases a <;> cases b <;> simp [cheaper] <;> omega

private theorem table_sound {start emit t s a} (h : blockTable start emit t s = some a) :
    ValidPath 8 t s a.2 ∧ Respects start a.2 ∧ pathCost 8 emit a.2 = a.1 := by
  induction t generalizing s a with
  | zero =>
    simp only [blockTable] at h
    split at h
    · cases h
      refine ⟨⟨s.isLt, rfl, by simp, rfl⟩, ?_, rfl⟩
      unfold Respects; grind
    · contradiction
  | succ t ih =>
    let via := fun top => (blockTable start emit t (predecessor s top)).map (extend emit t s top)
    change cheaper (via 0) (via 1) = some a at h
    have branch : ∃ top, via top = some a := by
      rcases cheaper_mem (a := via 0) (b := via 1) with e | e
      · exact ⟨0, e ▸ h⟩
      · exact ⟨1, e ▸ h⟩
    obtain ⟨top, e⟩ := branch
    obtain ⟨old, ho, rfl⟩ := Option.map_eq_some_iff.mp e
    obtain ⟨⟨hs, hl, hb, he⟩, hr, hc⟩ := ih ho
    have win := shift_predState_eq_transWindow 8 s top (by decide) s.isLt top.isLt
    refine ⟨⟨hs, by simp [extend, hl], ?_, ?_⟩, hr, ?_⟩
    · intro b hmem
      simp only [extend, List.mem_append, List.mem_singleton] at hmem
      rcases hmem with h | rfl
      · exact hb _ h
      · omega
    · simp only [extend, endState_append_singleton, he, predecessor]
      exact nextState_predState 8 s top (by decide) s.isLt top.isLt
    · simp only [extend, pathCost, pathCostFrom_append_singleton, hl, he, predecessor,
        Nat.zero_add, win]; rw [← hc]; rfl

private def Bounded (o : Option Entry) (n : Nat) := ∃ a, o = some a ∧ a.1 ≤ n

private theorem cheaper_bound {a b n} (h : Bounded a n ∨ Bounded b n) : Bounded (cheaper a b) n := by
  cases a <;> cases b <;> simp_all [cheaper, Bounded] <;> split <;> omega

private theorem table_complete {start emit t s p} (hv : ValidPath 8 t s.val p) (hr : Respects start p) :
    Bounded (blockTable start emit t s) (pathCost 8 emit p) := by
  induction t generalizing s p with
  | zero =>
    obtain ⟨_, hl, _, he⟩ := hv
    have hn : p.bits = [] := List.length_eq_zero_iff.mp hl
    have hs : p.start = s.val := by simpa [hn, endState] using he
    have init : start = none ∨ start = some s := by
      cases start with
      | none => simp
      | some z => exact Or.inr (congrArg some (Fin.ext ((hr z rfl).symm.trans hs)))
    simp [Bounded, blockTable, init]
  | succ t ih =>
    obtain ⟨hs, hl, hb, he⟩ := hv
    obtain ⟨bs,b,hbs,hlen⟩ := list_snoc_of_succ_len p.bits t hl
    let prev := endState 8 p.start bs
    have hp : prev < 256 := endState_lt 8 _ _ hs
    let top : Fin 2 := ⟨prev >>> 7, msb_lt_two 8 prev (by decide) hp⟩
    have hb' := hb b (by simp [hbs])
    have step : nextState 8 prev b = s.val := by simpa [prev, hbs] using he
    have back : (predecessor s top).val = prev := by
      change predState 8 s.val (prev >>> 7) = prev
      rw [← step]; exact predState_nextState 8 prev b (by decide) hp hb'
    have win : transWindow 8 s top = (prev <<< 1) ||| b := by
      rw [← step]; exact transWindow_nextState 8 prev b (by decide) hp hb'
    have valid : ValidPath 8 t (predecessor s top) ⟨p.start,bs⟩ :=
      ⟨hs,hlen,fun x hx => hb x (by simp [hbs,hx]), back.symm⟩
    obtain ⟨a,ha,hle⟩ := ih valid hr
    have bound : Bounded ((blockTable start emit t (predecessor s top)).map (extend emit t s top))
        (pathCost 8 emit p) := by
      refine ⟨_, by rw [ha]; rfl, ?_⟩
      simp only [extend, win, pathCost, hbs, pathCostFrom_append_singleton, hlen, Nat.zero_add]
      exact Nat.add_le_add_right hle _
    apply cheaper_bound
    have ht := top.isLt
    have casesTop : top = 0 ∨ top = 1 := by
      rcases (show top.val = 0 ∨ top.val = 1 by omega) with h | h
      · exact Or.inl (Fin.ext h)
      · exact Or.inr (Fin.ext h)
    rcases casesTop with h | h
    · exact Or.inl (h ▸ bound)
    · exact Or.inr (h ▸ bound)

private theorem firstMin_spec {f : Fin 256 → Option Nat} {s n} (h : f s = some n) :
    ∃ k, f (firstMinState f) = some k ∧ k ≤ n := by
  let xs := (List.finRange 256).filter (fun z => (f z).isSome)
  have hm : s ∈ xs := List.mem_filter.mpr ⟨List.mem_finRange s, by simp [h]⟩
  have hn := List.ne_nil_of_mem hm
  let z := xs.minOn (fun j => (f j).getD 0) hn
  have hz : firstMinState f = z := dite_eq_right hn
  have hj : z ∈ xs := List.minOn_mem
  obtain ⟨k,hk⟩ := Option.isSome_iff_exists.mp (List.mem_filter.mp hj).2
  have le : (f z).getD 0 ≤ (f s).getD 0 := List.apply_minOn_le_of_mem (f := fun j => (f j).getD 0) hm
  exact ⟨k,hz ▸ hk, by simpa [hk,h] using le⟩

/-- Block-level exact-cost optimality, including a short final block (COMMIT_COLUMNS = 128).
    This does not assert whole-row optimality across commitments or exactness for binned floats. -/
theorem blockPath_optimal (start : Option (Fin 256)) (emit : Nat → Nat → Nat) (T : Nat) :
    let p := blockPath start emit T
    ValidPath 8 T (firstMinState (blockDP start emit T)) p ∧ Respects start p ∧
    ∀ (s : Fin 256) q, ValidPath 8 T s q → Respects start q → pathCost 8 emit p ≤ pathCost 8 emit q := by
  let z := start.getD 0
  let seed : TrellisPath := ⟨z.val, List.replicate T 0⟩
  let s : Fin 256 := ⟨endState 8 z.val seed.bits, endState_lt 8 _ _ z.isLt⟩
  have hv : ValidPath 8 T s seed := ⟨z.isLt, List.length_replicate, by simp [seed], rfl⟩
  have hr : Respects start seed := by intro j h; simp [seed,z,h]
  obtain ⟨a,ha,_⟩ := table_complete (emit := emit) hv hr
  have hd : blockDP start emit T s = some a.1 := by rw [← table_cost,ha]; rfl
  obtain ⟨k,hk,_⟩ := firstMin_spec hd
  obtain ⟨best,he,eq⟩ := Option.map_eq_some_iff.mp ((table_cost ..).trans hk)
  obtain ⟨valid,respects,cost⟩ := table_sound he
  dsimp only; rw [blockPath, trace_agrees he]
  refine ⟨valid,respects,?_⟩
  intro j q hvq hrq
  obtain ⟨b,hb,hl⟩ := table_complete (emit := emit) hvq hrq
  have hj : blockDP start emit T j = some b.1 := by rw [← table_cost,hb]; rfl
  obtain ⟨m,hm,le⟩ := firstMin_spec hj
  rw [hk] at hm
  rw [cost, eq, Option.some.inj hm]
  exact Nat.le_trans le hl

/-- Windows actually emitted while shifting the bits of a traceback in forward order. -/
def pathWindows : Nat → List Nat → List (BitVec 9)
  | _, [] => []
  | s, b :: bs => BitVec.ofNat 9 ((s <<< 1) ||| b) :: pathWindows (nextState 8 s b) bs

private theorem windows_append (s : Nat) (xs ys : List Nat) :
    pathWindows s (xs ++ ys) = pathWindows s xs ++ pathWindows (endState 8 s xs) ys := by
  induction xs generalizing s with
  | nil => rfl
  | cons b bs ih => simp [pathWindows, endState, ih]

private theorem windows_chain (s : Nat) (bs : List Nat) (hs : s < 256) (hb : ∀ b ∈ bs, b < 2)
    (i j : Fin (pathWindows s bs).length) (h : j.val = i.val + 1) :
    ((pathWindows s bs)[j.val]).toNat >>> 1 = ((pathWindows s bs)[i.val]).toNat &&& 255 := by
  induction bs generalizing s with
  | nil => exact False.elim (Nat.not_lt_zero _ i.isLt)
  | cons b bs ih =>
    have hb' := hb b (by simp)
    have tail : ∀ x ∈ bs, x < 2 := fun x hx => hb x (by simp [hx])
    obtain ⟨i,hi⟩ := i; obtain ⟨j,hj⟩ := j
    change j = i + 1 at h; subst j
    cases i with
    | zero =>
      cases bs with
      | nil => simp [pathWindows] at hj
      | cons c cs =>
        have hc := tail c (by simp)
        have arith (x bit : Nat) (hbit : bit < 2) : (x <<< 1) ||| bit = x*2 + bit := by
          rw [← Nat.shiftLeft_add_eq_or_of_lt (by omega : bit < 2^1), Nat.shiftLeft_eq]
        simp only [pathWindows, List.getElem_cons_succ, List.getElem_cons_zero, BitVec.toNat_ofNat,
          Nat.shiftRight_eq_div_pow, nextState, arith _ b hb', arith _ c hc]
        change _ = _ &&& (2^8-1)
        rw [Nat.and_two_pow_sub_one_eq_mod]; omega
    | succ n =>
      apply ih (nextState 8 s b) (nextState_lt ..) tail ⟨n, by simpa [pathWindows] using hi⟩
        ⟨n+1, by simpa [pathWindows] using hj⟩ rfl

/-- Every adjacent pair in the concatenated output overlaps by eight bits, including
    the last window of the first block and the first window of its fixed-start successor. -/
theorem committed_windows_stitch (start : Option (Fin 256)) (e₁ e₂ : Nat → Nat → Nat) (T U : Nat) :
    let p₁ := blockPath start e₁ T
    let end₁ := firstMinState (blockDP start e₁ T)
    let p₂ := blockPath (some end₁) e₂ U
    let ws := pathWindows p₁.start p₁.bits ++ pathWindows p₂.start p₂.bits
    endState 8 p₁.start p₁.bits = end₁.val ∧ p₂.start = end₁.val ∧
      ∀ i j : Fin ws.length, j.val = i.val + 1 → ws[j.val].toNat >>> 1 = ws[i.val].toNat &&& 255 := by
  dsimp only
  obtain ⟨⟨hs,_,hb,he⟩,_,_⟩ := blockPath_optimal start e₁ T
  obtain ⟨⟨_,_,hc,_⟩,hr,_⟩ := blockPath_optimal (some (firstMinState (blockDP start e₁ T))) e₂ U
  have fixed := hr _ rfl
  refine ⟨he, fixed, ?_⟩
  let chained := fun ws : List (BitVec 9) => ∀ i j : Fin ws.length, j.val = i.val + 1 →
    ws[j.val].toNat >>> 1 = ws[i.val].toNat &&& 255
  change chained (_ ++ _)
  rw [fixed.trans he.symm, ← windows_append]
  apply windows_chain _ _ hs
  intro x hx
  exact (List.mem_append.mp hx).elim (hb x) (hc x)

/-- Update the stored row (start byte and planes together), not just a score or decoded view. -/
def storedRows {R Row : Type} (old cand : R → Row) (oldScore newScore : R → Nat) (i : R) : Row :=
  if newScore i < oldScore i then cand i else old i

/-- `decode` may be the packed-byte decoder: its two input correctness hypotheses
    can be supplied by `TrellisBitplane.unpack_pack_at`. A tie preserves the old bytes. -/
theorem resnap_stored_index {R C Row : Type} (decode : Row → C → Nat) (old cand : R → Row)
    (oldScore newScore : R → Nat) (oldIdx candIdx : R → C → Nat)
    (ho : ∀ i j, decode (old i) j = oldIdx i j) (hc : ∀ i j, decode (cand i) j = candIdx i j)
    (i : R) (j : C) : decode (storedRows old cand oldScore newScore i) j =
      if newScore i < oldScore i then candIdx i j else oldIdx i j := by
  by_cases h : newScore i < oldScore i <;> simp [storedRows, h, ho, hc]

#print axioms committed_windows_stitch
#print axioms resnap_stored_index
#print axioms blockPath_optimal
#print axioms nextState_predState
#print axioms viterbiCost_le_any_path
#print axioms viterbiPath_valid
#print axioms viterbiPath_cost_eq
#print axioms viterbi8_bellman_optimal
#print axioms resnapRows_totalErr_le
#print axioms resnapRow_zero_err_no_flip

end SynHalo.ViterbiMonotonic
