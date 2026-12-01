import Std

/-! Formal verification of the Exact-RD lower-convex-hull upgrade structure and
globally optimal 2-class integer knapsack (`gate-up` cost 2, `down` cost 1) under
an exact byte budget. -/
namespace SynHalo.ExactRDKnapsack

/-- A list of marginal `Nat` gains sorted in non-increasing order (`x ≥ y` pairwise). -/
abbrev SortedNonInc (xs : List Nat) : Prop :=
  xs.Pairwise (· ≥ ·)

/-- Sum of the first `k` marginal gains in `xs`. -/
def prefixSum (xs : List Nat) (k : Nat) : Nat :=
  (xs.take k).sum

/-- Sum of elements of `xs` at index list `idx` (`0` out of bounds). -/
def sumAt (xs : List Nat) (idx : List Nat) : Nat :=
  (idx.map (fun i => xs[i]?.getD 0)).sum

/-- Prefix-pair objective at `k_gu` gate-up upgrades and saturating down upgrades. -/
def twoClassObjective (gu dn : List Nat) (budget k_gu : Nat) : Nat :=
  prefixSum gu k_gu + prefixSum dn (min dn.length (budget - 2 * k_gu))

/-- Exact 2-class knapsack sweep over `0 ≤ k_gu ≤ min gu.length (budget / 2)`. -/
def bestTwoClassGain (gu dn : List Nat) (budget : Nat) : Nat :=
  (List.range (min gu.length (budget / 2) + 1)).foldl
    (fun best k_gu => max best (twoClassObjective gu dn budget k_gu)) 0

private theorem getOpt_pos_cons (x : Nat) (xs : List Nat) {i : Nat} (hi : 0 < i) :
    (x :: xs)[i]?.getD 0 = xs[i - 1]?.getD 0 := by
  cases i with
  | zero => omega
  | succ j => rfl

private theorem getOpt_mem_of_lt (xs : List Nat) {j : Nat} (hj : j < xs.length) :
    xs[j]?.getD 0 ∈ xs := by
  induction xs generalizing j with
  | nil => simp at hj
  | cons y ys ih =>
    cases j with
    | zero => simp
    | succ k =>
      have hk : k < ys.length := by simpa using hj
      exact List.mem_cons_of_mem y (ih hk)

private theorem sumAt_cons_shift (x : Nat) (xs : List Nat) (idx : List Nat)
    (hpos : ∀ i ∈ idx, 0 < i) :
    sumAt (x :: xs) idx = sumAt xs (idx.map (· - 1)) := by
  induction idx with
  | nil => rfl
  | cons i rest ih =>
    have hi : 0 < i := hpos i (by simp)
    have hrest : ∀ j ∈ rest, 0 < j := fun j hj => hpos j (by simp [hj])
    have hrec := ih hrest
    unfold sumAt at hrec ⊢
    simp only [List.map_cons, List.sum_cons, getOpt_pos_cons x xs hi, hrec]

private theorem nodup_map_pred (idx : List Nat) (hnodup : idx.Nodup) (hpos : ∀ i ∈ idx, 0 < i) :
    (idx.map (· - 1)).Nodup := by
  induction idx with
  | nil => simp
  | cons i rest ih =>
    rw [List.nodup_cons] at hnodup
    rcases hnodup with ⟨hnotmem, hrest_nd⟩
    simp only [List.map_cons, List.nodup_cons, List.mem_map]
    refine ⟨?_, ih hrest_nd (fun j hj => hpos j (by simp [hj]))⟩
    rintro ⟨j, hj_mem, hj_eq⟩
    have hi : 0 < i := hpos i (by simp)
    have hj : 0 < j := hpos j (by simp [hj_mem])
    have heq : j = i := by omega
    subst heq
    exact hnotmem hj_mem

private theorem filter_pos_decomp (x : Nat) (xs : List Nat) (idx : List Nat)
    (hnodup : idx.Nodup) (hzero : 0 ∈ idx) :
    sumAt (x :: xs) idx = x + sumAt (x :: xs) (idx.filter (· != 0)) ∧
    (idx.filter (· != 0)).length + 1 = idx.length ∧
    (idx.filter (· != 0)).Nodup ∧
    ∀ i ∈ idx.filter (· != 0), 0 < i ∧ i ∈ idx := by
  induction idx with
  | nil => simp at hzero
  | cons a rest ih =>
    rw [List.nodup_cons] at hnodup
    rcases hnodup with ⟨ha_not_mem, hrest_nd⟩
    by_cases ha0 : a = 0
    · subst ha0
      have hfilt_eq : rest.filter (· != 0) = rest := by
        rw [List.filter_eq_self]
        intro b hb
        have hb_ne : b ≠ 0 := fun h => ha_not_mem (h ▸ hb)
        simp [hb_ne]
      rw [List.filter_cons_of_neg (by decide), hfilt_eq]
      refine ⟨?_, rfl, hrest_nd, ?_⟩
      · simp [sumAt]
      · intro b hb
        have hb_ne : b ≠ 0 := fun h => ha_not_mem (h ▸ hb)
        exact ⟨by omega, List.mem_cons_of_mem 0 hb⟩
    · have h0_rest : 0 ∈ rest := by
        rcases List.mem_cons.mp hzero with h | h
        · exact False.elim (ha0 h.symm)
        · exact h
      obtain ⟨hsum, hlen, hnd, hmem⟩ := ih hrest_nd h0_rest
      have ha_true : (a != 0) = true := bne_iff_ne.mpr ha0
      rw [List.filter_cons_of_pos (p := fun y => y != 0) ha_true]
      refine ⟨?_, ?_, ?_, ?_⟩
      · unfold sumAt at hsum ⊢
        simp only [List.map_cons, List.sum_cons, hsum]
        omega
      · simp [hlen]
      · rw [List.nodup_cons]
        refine ⟨?_, hnd⟩
        intro ha_in_filt
        exact ha_not_mem (hmem a ha_in_filt).2
      · intro b hb
        rcases List.mem_cons.mp hb with rfl | hb_rest
        · exact ⟨by omega, by simp⟩
        · exact ⟨(hmem b hb_rest).1, List.mem_cons_of_mem a (hmem b hb_rest).2⟩

/-- Taking the first `min k xs.length` items maximizes total gain among all `≤ k`-element subsets of `SortedNonInc xs`. -/
theorem prefixSum_max_over_sublists (xs : List Nat) (hsort : SortedNonInc xs)
    (idx : List Nat) (k : Nat)
    (hnodup : idx.Nodup) (hvalid : ∀ i ∈ idx, i < xs.length) (hlen : idx.length ≤ k) :
    sumAt xs idx ≤ prefixSum xs (min k xs.length) := by
  induction xs generalizing idx k with
  | nil =>
    cases idx with
    | nil => simp [sumAt, prefixSum]
    | cons i _ =>
      have := hvalid i (by simp)
      simp at this
  | cons x xs' ih =>
    rw [SortedNonInc, List.pairwise_cons] at hsort
    rcases hsort with ⟨hx_ge, hsort'⟩
    cases idx with
    | nil => simp [sumAt]
    | cons i0 rest =>
      cases k with
      | zero => simp at hlen
      | succ k' =>
        have hmin : min (k' + 1) (x :: xs').length = min k' xs'.length + 1 := by
          simp [Nat.succ_min_succ]
        rw [hmin]
        simp only [prefixSum, List.take_succ_cons, List.sum_cons]
        by_cases h0 : 0 ∈ (i0 :: rest)
        · obtain ⟨hsum, hflen, hfnd, hfmem⟩ := filter_pos_decomp x xs' (i0 :: rest) hnodup h0
          let pos := (i0 :: rest).filter (· != 0)
          have hpos_gt : ∀ i ∈ pos, 0 < i := fun i hi => (hfmem i hi).1
          rw [hsum, sumAt_cons_shift x xs' pos hpos_gt]
          have hnd' : (pos.map (· - 1)).Nodup := nodup_map_pred pos hfnd hpos_gt
          have hval' : ∀ j ∈ pos.map (· - 1), j < xs'.length := by
            intro j hj
            rcases List.mem_map.mp hj with ⟨i, hi_pos, rfl⟩
            have hi_lt : i < xs'.length + 1 := by
              simpa using hvalid i (hfmem i hi_pos).2
            have hi_pos' : 0 < i := hpos_gt i hi_pos
            omega
          have hlen' : (pos.map (· - 1)).length ≤ k' := by
            have hpos_len : pos.length + 1 = (i0 :: rest).length := hflen
            simp only [List.length_map]
            omega
          have hrec := ih hsort' (pos.map (· - 1)) k' hnd' hval' hlen'
          exact Nat.add_le_add_left hrec x
        · have hpos_all : ∀ i ∈ (i0 :: rest), 0 < i := by
            intro i hi
            by_cases iz : i = 0
            · subst iz; exact False.elim (h0 hi)
            · omega
          have hi0_pos : 0 < i0 := hpos_all i0 (by simp)
          have hi0_lt : i0 - 1 < xs'.length := by
            have := hvalid i0 (by simp)
            simp at this
            omega
          have hi0_le_x : (x :: xs')[i0]?.getD 0 ≤ x := by
            rw [getOpt_pos_cons x xs' hi0_pos]
            exact hx_ge _ (getOpt_mem_of_lt xs' hi0_lt)
          have hrest_pos : ∀ i ∈ rest, 0 < i := fun i hi => hpos_all i (by simp [hi])
          rw [List.nodup_cons] at hnodup
          have hnd' : (rest.map (· - 1)).Nodup := nodup_map_pred rest hnodup.2 hrest_pos
          have hval' : ∀ j ∈ rest.map (· - 1), j < xs'.length := by
            intro j hj
            rcases List.mem_map.mp hj with ⟨i, hi_rest, rfl⟩
            have hi_lt : i < xs'.length + 1 := by
              simpa using hvalid i (by simp [hi_rest])
            have hi_pos' : 0 < i := hrest_pos i hi_rest
            omega
          have hlen' : (rest.map (· - 1)).length ≤ k' := by
            simp only [List.length_map]
            simp at hlen
            omega
          have hrec := ih hsort' (rest.map (· - 1)) k' hnd' hval' hlen'
          simp only [sumAt, List.map_cons, List.sum_cons]
          have hshift := sumAt_cons_shift x xs' rest hrest_pos
          unfold sumAt at hshift hrec
          rw [hshift]
          exact Nat.add_le_add hi0_le_x hrec

private theorem foldl_max_ge_init (f : Nat → Nat) (xs : List Nat) (init : Nat) :
    init ≤ xs.foldl (fun best k => max best (f k)) init := by
  induction xs generalizing init with
  | nil => exact Nat.le_refl init
  | cons x rest ih =>
    simp only [List.foldl_cons]
    exact Nat.le_trans (Nat.le_max_left init (f x)) (ih (max init (f x)))

private theorem foldl_max_ge_of_mem (f : Nat → Nat) (xs : List Nat) (init k : Nat) (hk : k ∈ xs) :
    f k ≤ xs.foldl (fun best j => max best (f j)) init := by
  induction xs generalizing init with
  | nil => simp at hk
  | cons x rest ih =>
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hk with rfl | hk_rest
    · exact Nat.le_trans (Nat.le_max_right init (f k)) (foldl_max_ge_init f rest (max init (f k)))
    · exact ih (max init (f x)) hk_rest

private theorem foldl_max_achieved_aux (f : Nat → Nat) (xs : List Nat) (init k0 : Nat)
    (hinit : f k0 = init) :
    ∃ k, (k = k0 ∨ k ∈ xs) ∧ f k = xs.foldl (fun best j => max best (f j)) init := by
  induction xs generalizing init k0 with
  | nil => exact ⟨k0, Or.inl rfl, hinit⟩
  | cons x rest ih =>
    simp only [List.foldl_cons]
    by_cases hle : init ≤ f x
    · have hmax : max init (f x) = f x := Nat.max_eq_right hle
      rw [hmax]
      obtain ⟨k, hk_mem, hk_eq⟩ := ih (f x) x rfl
      rcases hk_mem with rfl | hk_in_rest
      · exact ⟨k, Or.inr (by simp), hk_eq⟩
      · exact ⟨k, Or.inr (List.mem_cons_of_mem x hk_in_rest), hk_eq⟩
    · have hmax : max init (f x) = init := Nat.max_eq_left (by omega)
      rw [hmax]
      obtain ⟨k, hk_mem, hk_eq⟩ := ih init k0 hinit
      rcases hk_mem with rfl | hk_in_rest
      · exact ⟨k, Or.inl rfl, hk_eq⟩
      · exact ⟨k, Or.inr (List.mem_cons_of_mem x hk_in_rest), hk_eq⟩

/-- Global Optimality: `bestTwoClassGain` dominates every feasible index-subset pair `(guIdx, dnIdx)`
satisfying `2 * guIdx.length + dnIdx.length ≤ budget`. -/
theorem bestTwoClassGain_ge_any_feasible (gu dn : List Nat)
    (hgu_sort : SortedNonInc gu) (hdn_sort : SortedNonInc dn)
    (budget : Nat) (guIdx dnIdx : List Nat)
    (hgu_nd : guIdx.Nodup) (hgu_val : ∀ i ∈ guIdx, i < gu.length)
    (hdn_nd : dnIdx.Nodup) (hdn_val : ∀ i ∈ dnIdx, i < dn.length)
    (hbud : 2 * guIdx.length + dnIdx.length ≤ budget) :
    sumAt gu guIdx + sumAt dn dnIdx ≤ bestTwoClassGain gu dn budget := by
  let k_gu := min guIdx.length gu.length
  have hk_gu_le_len : k_gu ≤ gu.length := Nat.min_le_right _ _
  have hk_gu_le_idx : k_gu ≤ guIdx.length := Nat.min_le_left _ _
  have hk_gu_le_half : k_gu ≤ budget / 2 := by omega
  have hk_gu_mem : k_gu ∈ List.range (min gu.length (budget / 2) + 1) := by
    rw [List.mem_range]
    omega
  have hgu_bound : sumAt gu guIdx ≤ prefixSum gu k_gu :=
    prefixSum_max_over_sublists gu hgu_sort guIdx guIdx.length hgu_nd hgu_val (Nat.le_refl _)
  have hdn_len : dnIdx.length ≤ budget - 2 * k_gu := by omega
  have hdn_bound : sumAt dn dnIdx ≤ prefixSum dn (min dn.length (budget - 2 * k_gu)) := by
    have h := prefixSum_max_over_sublists dn hdn_sort dnIdx (budget - 2 * k_gu) hdn_nd hdn_val hdn_len
    rwa [Nat.min_comm] at h
  have hcand_le : twoClassObjective gu dn budget k_gu ≤ bestTwoClassGain gu dn budget :=
    foldl_max_ge_of_mem (twoClassObjective gu dn budget) _ 0 k_gu hk_gu_mem
  exact Nat.le_trans (Nat.add_le_add hgu_bound hdn_bound) hcand_le

/-- Achievability: `bestTwoClassGain` is realized by feasible prefix counts `(k_gu, k_dn)`. -/
theorem bestTwoClassGain_achieved (gu dn : List Nat) (budget : Nat) :
    ∃ k_gu k_dn : Nat,
      k_gu ≤ gu.length ∧
      k_dn ≤ dn.length ∧
      2 * k_gu + k_dn ≤ budget ∧
      prefixSum gu k_gu + prefixSum dn k_dn = bestTwoClassGain gu dn budget := by
  let n := min gu.length (budget / 2)
  have hrange : List.range (n + 1) = 0 :: (List.range n).map (· + 1) := List.range_succ_eq_map
  unfold bestTwoClassGain
  change ∃ k_gu k_dn, k_gu ≤ gu.length ∧ k_dn ≤ dn.length ∧ 2 * k_gu + k_dn ≤ budget ∧
    prefixSum gu k_gu + prefixSum dn k_dn =
      (List.range (n + 1)).foldl (fun best k => max best (twoClassObjective gu dn budget k)) 0
  rw [hrange, List.foldl_cons]
  have hmax0 : max 0 (twoClassObjective gu dn budget 0) = twoClassObjective gu dn budget 0 :=
    Nat.max_eq_right (Nat.zero_le _)
  rw [hmax0]
  obtain ⟨k_gu, hk_mem, hk_eq⟩ :=
    foldl_max_achieved_aux (twoClassObjective gu dn budget) ((List.range n).map (· + 1))
      (twoClassObjective gu dn budget 0) 0 rfl
  have hk_in_range : k_gu ∈ List.range (n + 1) := by
    rw [hrange]
    rcases hk_mem with rfl | hin
    · simp
    · exact List.mem_cons_of_mem 0 hin
  rw [List.mem_range] at hk_in_range
  have hk_le_gu : k_gu ≤ gu.length := by omega
  have hk_le_half : 2 * k_gu ≤ budget := by omega
  let k_dn := min dn.length (budget - 2 * k_gu)
  exact ⟨k_gu, k_dn, hk_le_gu, Nat.min_le_left _ _, by omega, hk_eq⟩

/-- Exact byte-budget guarantee: converting `targetBytes` to integer `unitBytes` budget units
never exceeds `targetBytes`. -/
theorem byte_budget_respected (overhead least baseBytes k_gu k_dn unitBytes targetBytes : Nat)
    (hunits : 2 * k_gu + k_dn ≤ (targetBytes - overhead - least * baseBytes) / unitBytes)
    (hbase : overhead + least * baseBytes ≤ targetBytes) :
    overhead + least * baseBytes + k_gu * (2 * unitBytes) + k_dn * unitBytes ≤ targetBytes := by
  let rem := targetBytes - overhead - least * baseBytes
  have hmul : (2 * k_gu + k_dn) * unitBytes ≤ rem := by
    by_cases hu : unitBytes = 0
    · subst hu; simp
    · exact Nat.le_trans (Nat.mul_le_mul_right unitBytes hunits) (Nat.div_mul_le_self rem unitBytes)
  have hexpand : k_gu * (2 * unitBytes) + k_dn * unitBytes = (2 * k_gu + k_dn) * unitBytes := by
    rw [Nat.add_mul, ← Nat.mul_assoc, Nat.mul_comm k_gu 2]
  omega

/-- Distortion at `2 + m` bits (`m ∈ {0, 1, 2, 3}` corresponding to `2, 3, 4, 5` bits). -/
def distortionAt (d2 d3 d4 d5 m : Nat) : Nat :=
  match m with
  | 0 => d2
  | 1 => d3
  | 2 => d4
  | _ => d5

/-- Contiguous single-bit upgrade transitions `2 → 3 → 4 → 5`. -/
def upgradeBitSteps : List (Nat × Nat) :=
  [(2, 3), (3, 4), (4, 5)]

/-- Convex non-increasing distortions `(d2, d3, d4, d5)` yield `SortedNonInc` marginal gains
whose `m`-step prefix telescopes cleanly to `d2 - d_{2+m}` over contiguous bit transitions `2 → ⋯ → 2 + m`. -/
theorem convex_prefix_upgrades (d2 d3 d4 d5 : Nat)
    (h23 : d3 ≤ d2) (h34 : d4 ≤ d3) (h45 : d5 ≤ d4)
    (hconv1 : d3 - d4 ≤ d2 - d3) (hconv2 : d4 - d5 ≤ d3 - d4) :
    SortedNonInc [d2 - d3, d3 - d4, d4 - d5] ∧
    ∀ m : Nat, m ≤ 3 →
      prefixSum [d2 - d3, d3 - d4, d4 - d5] m = d2 - distortionAt d2 d3 d4 d5 m ∧
      distortionAt d2 d3 d4 d5 m + prefixSum [d2 - d3, d3 - d4, d4 - d5] m = d2 ∧
      ∀ i : Nat, i < m → upgradeBitSteps[i]? = some (2 + i, 2 + i + 1) := by
  refine ⟨?_, ?_⟩
  · simp [SortedNonInc]
    omega
  · intro m hm
    match m with
    | 0 =>
      simp [prefixSum, distortionAt]
    | 1 =>
      refine ⟨?_, ?_, ?_⟩
      · simp [prefixSum, distortionAt]
      · simp [prefixSum, distortionAt]; omega
      · intro i hi
        match i with
        | 0 => rfl
    | 2 =>
      refine ⟨?_, ?_, ?_⟩
      · simp [prefixSum, distortionAt]; omega
      · simp [prefixSum, distortionAt]; omega
      · intro i hi
        match i with
        | 0 => rfl
        | 1 => rfl
    | 3 =>
      refine ⟨?_, ?_, ?_⟩
      · simp [prefixSum, distortionAt]; omega
      · simp [prefixSum, distortionAt]; omega
      · intro i hi
        match i with
        | 0 => rfl
        | 1 => rfl
        | 2 => rfl

/-! The hull keeps the least-bit vertex even on a flat or increasing curve. An
unprofitable point is skipped; a profitable point may remove several old vertices. -/
private inductive Spine where
  | root
  | edge (prev : Spine) (right : Nat)

private def Spine.last (lo : Nat) : Spine → Nat
  | .root => lo
  | .edge _ b => b

private def gain (d : Nat → Rat) (a b : Nat) : Rat := (d a - d b) / ((b-a : Nat) : Rat)

private def Spine.gains (d : Nat → Rat) (lo : Nat) : Spine → List Rat
  | .root => []
  | .edge p b => p.gains d lo ++ List.replicate (b-p.last lo) (gain d (p.last lo) b)

/-- Interpolate from the left vertex of the segment containing `q`, independently
    of the expanded list of marginal gains. Queries past the hull clamp to its end. -/
private def Spine.value (d : Nat → Rat) (lo q : Nat) : Spine → Rat
  | .root => d lo
  | .edge p b => if q ≤ p.last lo then p.value d lo q else
      d (p.last lo) - gain d (p.last lo) b * ((min q b - p.last lo : Nat) : Rat)

private def Spine.good (d : Nat → Rat) (lo : Nat) : Spine → Prop
  | .root => True
  | .edge p b => p.good d lo ∧ p.last lo < b ∧ ∀ x ∈ p.gains d lo, gain d (p.last lo) b ≤ x

private def popVertex (d : Nat → Rat) (a b c : Nat) : Bool :=
  decide ((d b - d a) * ((c-b : Nat) : Rat) ≥ (d c - d b) * ((b-a : Nat) : Rat))

private theorem pop_iff (d a b c) (hab : a < b) (hbc : b < c) :
    popVertex d a b c = true ↔ gain d a b ≤ gain d b c := by
  let A : Rat := ((b-a : Nat) : Rat)
  let B : Rat := ((c-b : Nat) : Rat)
  have hA : 0 < A := Rat.natCast_pos.mpr (by omega)
  have hB : 0 < B := Rat.natCast_pos.mpr (by omega)
  have pos := Rat.mul_pos hA hB
  have scale (x y : Rat) : x ≤ y ↔ x*(A*B) ≤ y*(A*B) :=
    ⟨fun h => Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt pos), fun h => Rat.le_of_mul_le_mul_right h pos⟩
  simp only [popVertex, decide_eq_true_eq]
  change (d b-d a)*B ≥ (d c-d b)*A ↔ (d a-d b)/A ≤ (d b-d c)/B
  rw [scale, ← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt hA), Rat.mul_comm A B,
    ← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt hB)]; grind

/-- Pop on the cross-product comparison, including equality (a collinear vertex). -/
private def Spine.insert (d : Nat → Rat) (lo b : Nat) : Spine → Spine
  | .root => .edge .root b
  | .edge p a => if popVertex d (p.last lo) a b then p.insert d lo b else .edge (.edge p a) b

private theorem insert_last (d lo b) (p : Spine) : (p.insert d lo b).last lo = b := by
  induction p with
  | root => rfl
  | edge p a ih => unfold Spine.insert; split <;> first | exact ih | rfl

private theorem insert_good (d lo b) (p : Spine) (ok : p.good d lo) (hb : p.last lo < b) :
    (p.insert d lo b).good d lo := by
  induction p with
  | root => exact ⟨trivial,hb,by simp [Spine.gains]⟩
  | edge p a ih =>
    change a < b at hb
    obtain ⟨hp,ha,hle⟩ := ok
    unfold Spine.insert; split
    · exact ih hp (by omega)
    · rename_i keep
      have h := fun hle => keep ((pop_iff d _ _ _ ha hb).mpr hle)
      refine ⟨⟨hp,ha,hle⟩,hb,?_⟩
      intro x hx
      change gain d a b ≤ x
      rcases List.mem_append.mp hx with hx | hx
      · have := hle x hx; grind
      · rw [List.eq_of_mem_replicate hx]; grind

private def buildHull (d : Nat → Rat) (lo : Nat) : Nat → Spine
  | 0 => .root
  | n+1 => let p := buildHull d lo n; let b := lo+n+1
           if d b ≥ d (p.last lo) then p else p.insert d lo b

private theorem build_good (d lo n) : (buildHull d lo n).good d lo ∧
    (buildHull d lo n).last lo ≤ lo+n := by
  induction n with
  | zero => exact ⟨trivial,Nat.le_refl _⟩
  | succ n ih =>
    rw [buildHull]; split
    · exact ⟨ih.1, Nat.le_succ_of_le ih.2⟩
    · exact ⟨insert_good _ _ _ _ ih.1 (Nat.lt_succ_of_le ih.2), by rw [insert_last]; omega⟩

def hullGains (d : Nat → Rat) (lo hi : Nat) : List Rat := (buildHull d lo (hi-lo)).gains d lo

def hullValue (d : Nat → Rat) (lo hi q : Nat) : Rat := (buildHull d lo (hi-lo)).value d lo q

private theorem replicate_sum (r : Rat) (n : Nat) : (List.replicate n r).sum = r * (n : Rat) := by
  induction n with
  | zero => simp
  | succ n ih => simp only [List.replicate_succ,List.sum_cons,ih]; grind

private theorem spine_spec (d lo) (p : Spine) (ok : p.good d lo) :
    (p.gains d lo).Pairwise (· ≥ ·) ∧ lo + (p.gains d lo).length = p.last lo ∧
    p.value d lo (p.last lo) = d (p.last lo) ∧
    ∀ m ≤ (p.gains d lo).length, ((p.gains d lo).take m).sum = d lo - p.value d lo (lo+m) := by
  induction p with
  | root => simp [Spine.gains, Spine.last, Spine.value]; grind
  | edge p b ih =>
    obtain ⟨hp,hb,hall⟩ := ok
    obtain ⟨hs,hl,hv,hpref⟩ := ih hp
    have hn : ((b-p.last lo : Nat) : Rat) ≠ 0 := by exact_mod_cast (by omega : b-p.last lo ≠ 0)
    have segment := Rat.div_mul_cancel (a := d (p.last lo) - d b) hn
    change gain d (p.last lo) b * _ = _ at segment
    simp only [Spine.gains, List.length_append, List.length_replicate, Spine.last.eq_2]
    refine ⟨List.pairwise_append.mpr ⟨hs,by simp,?_⟩,by omega,?_,?_⟩
    · intro x hx y hy; rw [List.eq_of_mem_replicate hy]; exact hall x hx
    · simp [Spine.value, Nat.not_le_of_gt hb, segment]; grind
    · intro m hm
      by_cases h : m ≤ (p.gains d lo).length
      · rw [List.take_append_of_le_length h, hpref m h, Spine.value, ite_eq_left (by omega)]
      · have hfull := hpref (p.gains d lo).length (Nat.le_refl _)
        simp only [hl, hv, List.take_length] at hfull
        rw [List.take_append, List.take_of_length_le (by omega), List.take_replicate,
          Nat.min_eq_left (by omega), List.sum_append, replicate_sum, hfull, Spine.value,
          ite_eq_right (by omega), Nat.min_eq_left (by omega)]
        rw [show lo+m-p.last lo = m-(p.gains d lo).length by omega]; grind

/-- The marginal prefixes price the lower-convex-hull interpolated objective, not
    necessarily raw distortion at a skipped vertex. On a convex decreasing curve
    interpolation agrees with the raw curve at each supported integer width. -/
theorem hull_prefix_value (d : Nat → Rat) (lo hi : Nat) (_hlo : 2 ≤ lo) (_h : lo ≤ hi) (_hhi : hi ≤ 5) :
    (hullGains d lo hi).Pairwise (· ≥ ·) ∧ ∀ m ≤ (hullGains d lo hi).length,
      ((hullGains d lo hi).take m).sum = d lo - hullValue d lo hi (lo+m) := by
  have spec := spine_spec d lo _ (build_good d lo (hi-lo)).1
  exact ⟨spec.1,spec.2.2.2⟩

/-- Scan candidates 0 through `n` in ascending order. Strict comparison keeps the
    earlier witness when the scores tie. -/
private def firstPeak {α : Type} [LT α] [DecidableLT α] (f : Nat → α) : Nat → Nat
  | 0 => 0
  | n+1 => let old := firstPeak f n; if f old < f (n+1) then n+1 else old

private theorem firstPeak_spec {α : Type} [LE α] [LT α] [DecidableLT α]
    [Std.IsLinearOrder α] [Std.LawfulOrderLT α] (f : Nat → α) (n : Nat) :
    firstPeak f n ≤ n ∧ ∀ k ≤ n, f k ≤ f (firstPeak f n) ∧ (f k = f (firstPeak f n) → firstPeak f n ≤ k) := by
  induction n with
  | zero => simp [firstPeak]
  | succ n ih =>
    obtain ⟨hn, best⟩ := ih
    rw [firstPeak]; split
    · refine ⟨Nat.le_refl _, ?_⟩
      intro k hk
      by_cases he : k = n+1
      · subst k; grind
      · have := best k (by omega); grind
    · refine ⟨by omega, ?_⟩
      intro k hk
      by_cases he : k = n+1
      · subst k; grind
      · exact best k (by omega)

private def sweepObjective {α : Type} [Add α] [Zero α] (gu dn : List α) (budget k : Nat) : α :=
  (gu.take k).sum + (dn.take (min dn.length (budget - 2*k))).sum

/-- Works directly on rational hull gains as well as the original natural-valued gain model. -/
def solveCounts {α : Type} [Add α] [Zero α] [LT α] [DecidableLT α] (gu dn : List α) (budget : Nat) : Nat × Nat :=
  let k := firstPeak (sweepObjective gu dn budget) (min gu.length (budget/2))
  (k, min dn.length (budget - 2*k))

/-- The same first-max guarantee directly on fractional per-bit gains, with no rounding. -/
theorem solver_first_max_rat (gu dn : List Rat) (budget : Nat) :
    let (k,j) := solveCounts gu dn budget
    k ≤ min gu.length (budget/2) ∧ j = min dn.length (budget-2*k) ∧
    ∀ i ≤ min gu.length (budget/2),
      let gi := (gu.take i).sum + (dn.take (min dn.length (budget-2*i))).sum
      let best := (gu.take k).sum + (dn.take j).sum
      gi ≤ best ∧ (gi = best → k ≤ i) := by
  have h := firstPeak_spec (sweepObjective gu dn budget) (min gu.length (budget/2))
  exact ⟨h.1,rfl,h.2⟩

theorem solver_first_max (gu dn : List Nat) (budget : Nat) :
    let (k,j) := solveCounts gu dn budget
    k ≤ min gu.length (budget/2) ∧ j = min dn.length (budget-2*k) ∧
    prefixSum gu k + prefixSum dn j = bestTwoClassGain gu dn budget ∧
    ∀ i ≤ min gu.length (budget/2), twoClassObjective gu dn budget i = bestTwoClassGain gu dn budget → k ≤ i := by
  let n := min gu.length (budget/2)
  let f := twoClassObjective gu dn budget
  let k := firstPeak f n
  obtain ⟨hk,hbest⟩ := firstPeak_spec f n
  have low : f k ≤ bestTwoClassGain gu dn budget := foldl_max_ge_of_mem f _ 0 k (List.mem_range.mpr (by omega))
  have upper : bestTwoClassGain gu dn budget ≤ f k := by
    -- The fold's initial value is zero; every entry it visits is bounded by f k.
    unfold bestTwoClassGain
    suffices aux : ∀ (xs : List Nat) (base : Nat), base ≤ f k → (∀ i ∈ xs, i ≤ n) →
        xs.foldl (fun a i => max a (f i)) base ≤ f k from
      aux _ _ (Nat.zero_le _) (fun _ hm => Nat.le_of_lt_succ (List.mem_range.mp hm))
    intro xs
    induction xs with
    | nil => exact fun _ h _ => h
    | cons x xs ih =>
      intro base hb hm
      exact ih _ (Nat.max_le.mpr ⟨hb,(hbest x (hm x (by simp))).1⟩)
        (fun i h => hm i (List.mem_cons_of_mem _ h))
  have eq := Nat.le_antisymm low upper
  refine ⟨hk,rfl,eq,?_⟩
  intro i hi he
  exact (hbest i hi).2 (he.trans eq.symm)

theorem bestTwoClassGain_zero_budget (gu dn : List Nat) : bestTwoClassGain gu dn 0 = 0 := by
  simp [bestTwoClassGain, twoClassObjective, prefixSum, List.range_succ]

/-- Packed bytes for one expert, including one start byte per row and padding
    every row to a whole byte independently. Scales and file headers are excluded. -/
def packedBytes (rows cols bits : Nat) := rows + bits * rows * ((cols+7)/8)

private theorem sum_payload (rows cols least : Nat) (up : List Nat) :
    (up.map (fun u => packedBytes rows cols (least+u))).sum =
      up.length * packedBytes rows cols least + up.sum * (rows*((cols+7)/8)) := by
  induction up with
  | nil => simp
  | cons u us ih => simp only [List.map_cons,List.sum_cons,List.length_cons,ih]; unfold packedBytes; grind

/-- Distributing the selected upgrades among experts does not change their byte cost.
    `guUp` and `dnUp` are per-expert counts, not byte-rounded tensor-wide totals. -/
theorem allocated_payload_le {α : Type} [Add α] [Zero α] [LE α] [LT α] [DecidableLT α]
    [Std.IsLinearOrder α] [Std.LawfulOrderLT α] (gu dn : List α)
    (rg cg rd cd least target : Nat) (guUp dnUp : List Nat)
    (ratio : rg*((cg+7)/8) = 2*(rd*((cd+7)/8))) :
    let base := guUp.length * packedBytes rg cg least + dnUp.length * packedBytes rd cd least
    let unit := rd*((cd+7)/8)
    let counts := solveCounts gu dn ((target-base)/unit)
    base ≤ target → guUp.sum = counts.1 → dnUp.sum = counts.2 →
    (guUp.map (fun u => packedBytes rg cg (least+u))).sum +
      (dnUp.map (fun u => packedBytes rd cd (least+u))).sum ≤ target := by
  intro base unit counts hbase hgu hdn
  let budget := (target-base)/unit
  have hk : counts.1 ≤ min gu.length (budget/2) := (firstPeak_spec (sweepObjective gu dn budget) _).1
  have hj : counts.2 = min dn.length (budget-2*counts.1) := rfl
  have feasible : 2*guUp.sum + dnUp.sum ≤ budget := by omega
  have bytes := Nat.le_trans (Nat.mul_le_mul_right unit feasible) (Nat.div_mul_le_self (target-base) unit)
  rw [sum_payload, sum_payload, ratio]
  change _ + guUp.sum*(2*unit) + (_ + dnUp.sum*unit) ≤ target
  rw [Nat.add_mul, Nat.mul_comm 2 guUp.sum, Nat.mul_assoc] at bytes
  dsimp only [base] at *; omega

#print axioms solver_first_max_rat
#print axioms solver_first_max
#print axioms bestTwoClassGain_zero_budget
#print axioms allocated_payload_le
#print axioms hull_prefix_value
#print axioms prefixSum_max_over_sublists
#print axioms bestTwoClassGain_ge_any_feasible
#print axioms bestTwoClassGain_achieved
#print axioms byte_budget_respected
#print axioms convex_prefix_upgrades

end SynHalo.ExactRDKnapsack
