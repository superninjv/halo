import Std

/-! Formal verification of the 8-state-bit (256-state, 512-window) Ungerboeck Trellis codebook partitioning,
O(1) K-tile-local bitplane byte-pair window reconstruction vs. sequential shift-register
decoding, and flat `int16` LUT indexing (`z = (w <<< (bits - 1)) ||| c`). -/
namespace SynHalo.TrellisBitplane

abbrev STATE_BITS : Nat := 8
abbrev NUM_STATES : Nat := 1 <<< STATE_BITS
abbrev NUM_WINDOWS : Nat := 1 <<< (STATE_BITS + 1)

/-- Ungerboeck 256-state high parity check `0o515` (`333`, bit 0 set). -/
def h0 : BitVec 9 := 0o515#9

/-- Ungerboeck 256-state low parity check `0o362` (`242`, bit 0 clear). -/
def h1 : BitVec 9 := 0o362#9

/-- XOR parity of all 9 bits of a 9-bit transition window. -/
def bitParity9 (x : BitVec 9) : Bool :=
  ((((((((x.getLsbD 0 != x.getLsbD 1) != x.getLsbD 2) != x.getLsbD 3) != x.getLsbD 4) !=
    x.getLsbD 5) != x.getLsbD 6) != x.getLsbD 7) != x.getLsbD 8)

/-- Ungerboeck 4-way subset assignment `2 * parity(w & h0) + parity(w & h1) ∈ {0, 1, 2, 3}`. -/
def ungerboeckSubset (w : BitVec 9) : Nat :=
  2 * (if bitParity9 (w &&& h0) then 1 else 0) + (if bitParity9 (w &&& h1) then 1 else 0)

theorem ungerboeckSubset_lt_four (w : BitVec 9) : ungerboeckSubset w < 4 := by
  unfold ungerboeckSubset
  cases bitParity9 (w &&& h0) <;> cases bitParity9 (w &&& h1) <;> decide

private theorem h0_flip_lsb0 (w : BitVec 9) :
    bitParity9 ((w ^^^ 1#9) &&& h0) = !bitParity9 (w &&& h0) := by
  unfold bitParity9 h0
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor]
  have b0 : (1#9).getLsbD 0 = true := by decide
  have b1 : (1#9).getLsbD 1 = false := by decide
  have b2 : (1#9).getLsbD 2 = false := by decide
  have b3 : (1#9).getLsbD 3 = false := by decide
  have b4 : (1#9).getLsbD 4 = false := by decide
  have b5 : (1#9).getLsbD 5 = false := by decide
  have b6 : (1#9).getLsbD 6 = false := by decide
  have b7 : (1#9).getLsbD 7 = false := by decide
  have b8 : (1#9).getLsbD 8 = false := by decide
  have c0 : (333#9).getLsbD 0 = true := by decide
  simp only [b0, b1, b2, b3, b4, b5, b6, b7, b8, c0,
    Bool.bne_true, Bool.bne_false, Bool.and_true]
  generalize w.getLsbD 0 = x0
  generalize (w.getLsbD 1 && (333#9).getLsbD 1) = y1
  generalize (w.getLsbD 2 && (333#9).getLsbD 2) = y2
  generalize (w.getLsbD 3 && (333#9).getLsbD 3) = y3
  generalize (w.getLsbD 4 && (333#9).getLsbD 4) = y4
  generalize (w.getLsbD 5 && (333#9).getLsbD 5) = y5
  generalize (w.getLsbD 6 && (333#9).getLsbD 6) = y6
  generalize (w.getLsbD 7 && (333#9).getLsbD 7) = y7
  generalize (w.getLsbD 8 && (333#9).getLsbD 8) = y8
  have step (a b : Bool) : ((!a) != b) = Bool.not (a != b) := by
    cases a <;> cases b <;> rfl
  simp only [step]

private theorem h1_mask_lsb0 (w : BitVec 9) : ((w ^^^ 1#9) &&& h1) = (w &&& h1) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _hi
  cases i with
  | zero =>
    have hc : h1.getLsbD 0 = false := by decide
    rw [BitVec.getLsbD_and, BitVec.getLsbD_xor, BitVec.getLsbD_and, hc]
    simp
  | succ k =>
    have hb : (1#9).getLsbD (k + 1) = false := by
      change (1 : Nat).testBit (k + 1) = false
      exact Nat.testBit_lt_two_pow
        (Nat.lt_of_lt_of_le (by decide : 1 < 2 ^ 1) (Nat.pow_le_pow_right (by omega) (by omega)))
    rw [BitVec.getLsbD_and, BitVec.getLsbD_xor, BitVec.getLsbD_and, hb]
    simp

/-- Flipping the newest path bit (`w ^^^ 1#9`) always flips `h0` parity, preserves `h1` parity,
lands in a distinct subset, and preserves subset parity (subsets are `{0, 2}` or `{1, 3}`). -/
theorem ungerboeck_flip_newest_interleaves (w : BitVec 9) :
    bitParity9 ((w ^^^ 1#9) &&& h0) = !bitParity9 (w &&& h0) ∧
    bitParity9 ((w ^^^ 1#9) &&& h1) = bitParity9 (w &&& h1) ∧
    ungerboeckSubset (w ^^^ 1#9) ≠ ungerboeckSubset w ∧
    ungerboeckSubset (w ^^^ 1#9) % 2 = ungerboeckSubset w % 2 := by
  have hp0 := h0_flip_lsb0 w
  have hp1 : bitParity9 ((w ^^^ 1#9) &&& h1) = bitParity9 (w &&& h1) := by
    rw [h1_mask_lsb0]
  refine ⟨hp0, hp1, ?_, ?_⟩
  · unfold ungerboeckSubset
    rw [hp0, hp1]
    cases bitParity9 (w &&& h0) <;> cases bitParity9 (w &&& h1) <;> decide
  · unfold ungerboeckSubset
    rw [hp0, hp1]
    cases bitParity9 (w &&& h0) <;> cases bitParity9 (w &&& h1) <;> decide

/-- Extract MSB-first packed path bit at column `col` from byte stream `p0`. -/
def extractPathBit (p0 : Nat → BitVec 8) (col : Nat) : Nat :=
  ((p0 (col / 8)).toNat >>> (7 - (col % 8))) &&& 1

/-- Sequential 8-bit shift-register recurrence producing 9-bit trellis windows across columns. -/
def seqWindow (startState : BitVec 8) (p0 : Nat → BitVec 8) : Nat → Nat
  | 0 => (startState.toNat <<< 1) ||| extractPathBit p0 0
  | t + 1 => ((seqWindow startState p0 t &&& 0xFF) <<< 1) ||| extractPathBit p0 (t + 1)

/-- O(1) K-tile-local byte-pair window decoder used by fused Triton Trellis grouped GEMM. -/
def tileWindow (startState : BitVec 8) (p0 : Nat → BitVec 8) (b j : Nat) : Nat :=
  ((((if b = 0 then startState else p0 (b - 1)).toNat <<< 8) ||| (p0 b).toNat) >>> (7 - j)) &&& 0x1FF

private def pairWindow (prev cur : BitVec 8) (j : Nat) : Nat :=
  (((prev.toNat <<< 8) ||| cur.toNat) >>> (7 - j)) &&& 0x1FF

private theorem testBit_lt_pow {x n i : Nat} (hx : x < 2 ^ n) (hi : n ≤ i) :
    x.testBit i = false :=
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by omega) hi))

private theorem testBit_and_mask9 (x i : Nat) :
    (x &&& 0x1FF).testBit i = (decide (i < 9) && x.testBit i) := by
  change (x &&& (2 ^ 9 - 1)).testBit i = _
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.testBit_mod_two_pow]

private theorem testBit_and_mask8 (x i : Nat) :
    (x &&& 0xFF).testBit i = (decide (i < 8) && x.testBit i) := by
  change (x &&& (2 ^ 8 - 1)).testBit i = _
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.testBit_mod_two_pow]

private theorem testBit_and_mask1 (x i : Nat) :
    (x &&& 1).testBit i = (decide (i < 1) && x.testBit i) := by
  change (x &&& (2 ^ 1 - 1)).testBit i = _
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.testBit_mod_two_pow]

private theorem pairWindow_zero (prev cur : BitVec 8) :
    pairWindow prev cur 0 = (prev.toNat <<< 1) ||| ((cur.toNat >>> 7) &&& 1) := by
  unfold pairWindow
  apply Nat.eq_of_testBit_eq
  intro i
  rw [testBit_and_mask9, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft,
      Nat.testBit_or, Nat.testBit_shiftLeft, testBit_and_mask1, Nat.testBit_shiftRight]
  by_cases hi0 : i = 0
  · subst hi0
    have hcur : cur.toNat.testBit 7 = cur.toNat.testBit (7 - 0 + 0) := rfl
    simp
  · by_cases hi9 : i < 9
    · have hge8 : 7 - 0 + i ≥ 8 := by omega
      have hcur_hi : cur.toNat.testBit (7 - 0 + i) = false :=
        testBit_lt_pow cur.isLt (by omega)
      have hidx : 7 - 0 + i - 8 = i - 1 := by omega
      have hge1 : i ≥ 1 := by omega
      have hnlt1 : ¬ (i < 1) := by omega
      simp [hi9, hge8, hcur_hi, hidx, hge1, hnlt1]
    · have hprev_hi : prev.toNat.testBit (i - 1) = false :=
        testBit_lt_pow prev.isLt (by omega)
      have hnlt1 : ¬ (i < 1) := by omega
      simp [hi9, hprev_hi, hnlt1]

private theorem pairWindow_succ (prev cur : BitVec 8) (j : Nat) (hj : j + 1 < 8) :
    pairWindow prev cur (j + 1) =
      ((pairWindow prev cur j &&& 0xFF) <<< 1) ||| ((cur.toNat >>> (7 - (j + 1))) &&& 1) := by
  unfold pairWindow
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [testBit_and_mask9, testBit_and_mask8, testBit_and_mask1,
      Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases hi0 : i = 0
  · subst hi0
    have hn8 : ¬ (8 ≤ 6 - j) := by omega
    simp [hn8]
  · by_cases hi9 : i < 9
    · have hge1 : 1 ≤ i := by omega
      have hnlt1 : ¬ (i < 1) := by omega
      have him1_8 : i - 1 < 8 := by omega
      have him1_9 : i - 1 < 9 := by omega
      have hshift : 6 - j + i = 7 - j + (i - 1) := by omega
      simp [hi9, hge1, hnlt1, him1_8, him1_9, hshift]
    · have hn8 : ¬ (i - 1 < 8) := by omega
      have hnlt1 : ¬ (i < 1) := by omega
      simp [hi9, hn8, hnlt1]

private theorem pairWindow_seven_low8 (prev cur : BitVec 8) :
    pairWindow prev cur 7 &&& 0xFF = cur.toNat := by
  unfold pairWindow
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [testBit_and_mask8, testBit_and_mask9,
      Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft]
  by_cases hi8 : i < 8
  · have hi9 : i < 9 := by omega
    have hn8 : ¬ (8 ≤ i) := by omega
    simp [hi8, hi9, hn8]
  · have hcur_hi : cur.toNat.testBit i = false := testBit_lt_pow cur.isLt (by omega)
    simp [hi8, hcur_hi]

private theorem tileWindow_eq_seqWindow_block (startState : BitVec 8) (p0 : Nat → BitVec 8) :
    ∀ b j : Nat, j < 8 → tileWindow startState p0 b j = seqWindow startState p0 (8 * b + j)
  | 0, j, hj => by
    have step : ∀ k : Nat, k < 8 → pairWindow startState (p0 0) k = seqWindow startState p0 k := by
      intro k hk
      induction k with
      | zero =>
        simpa [seqWindow, extractPathBit] using pairWindow_zero startState (p0 0)
      | succ k ih =>
        have hk8 : k < 8 := by omega
        have hdiv : (k + 1) / 8 = 0 := by omega
        have hmod : (k + 1) % 8 = k + 1 := by omega
        rw [seqWindow, ← ih hk8, extractPathBit, hdiv, hmod]
        exact pairWindow_succ startState (p0 0) k hk
    simpa [tileWindow, pairWindow] using step j hj
  | b + 1, j, hj => by
    have ih_prev := tileWindow_eq_seqWindow_block startState p0 b 7 (by omega)
    have hlow8 : seqWindow startState p0 (8 * b + 7) &&& 0xFF = (p0 b).toNat := by
      rw [← ih_prev]
      simpa [tileWindow, pairWindow] using pairWindow_seven_low8 (if b = 0 then startState else p0 (b - 1)) (p0 b)
    have step : ∀ k : Nat, k < 8 →
        pairWindow (p0 b) (p0 (b + 1)) k = seqWindow startState p0 (8 * (b + 1) + k) := by
      intro k hk
      induction k with
      | zero =>
        have hcol : 8 * (b + 1) + 0 = (8 * b + 7) + 1 := by omega
        have hdiv : ((8 * b + 7) + 1) / 8 = b + 1 := by omega
        have hmod : ((8 * b + 7) + 1) % 8 = 0 := by omega
        rw [hcol, seqWindow, hlow8, extractPathBit, hdiv, hmod]
        simpa using pairWindow_zero (p0 b) (p0 (b + 1))
      | succ k ih =>
        have hk8 : k < 8 := by omega
        have hcol : 8 * (b + 1) + (k + 1) = (8 * (b + 1) + k) + 1 := by omega
        have hdiv : ((8 * (b + 1) + k) + 1) / 8 = b + 1 := by omega
        have hmod : ((8 * (b + 1) + k) + 1) % 8 = k + 1 := by omega
        rw [hcol, seqWindow, ← ih hk8, extractPathBit, hdiv, hmod]
        exact pairWindow_succ (p0 b) (p0 (b + 1)) k hk
    simpa [tileWindow, pairWindow] using step j hj

/-- K-tile independence of fused Trellis decode: the O(1) byte-pair tile decoder matches
the sequential 8-bit shift-register window recurrence across every byte `b` and lane `j < 8`. -/
theorem tileWindow_eq_seqWindow (startState : BitVec 8) (p0 : Nat → BitVec 8) (b j : Nat)
    (hj : j < 8) :
    tileWindow startState p0 b j = seqWindow startState p0 (8 * b + j) :=
  tileWindow_eq_seqWindow_block startState p0 b j hj

/-- Flat codebook lookup index `z = (w <<< (bits - 1)) ||| c`. -/
def flatIndex (bits w c : Nat) : Nat :=
  (w <<< (bits - 1)) ||| c

private theorem flatIndex_shiftRight (bits w c : Nat) (hc : c < 2 ^ (bits - 1)) :
    flatIndex bits w c >>> (bits - 1) = w := by
  unfold flatIndex
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft]
  have hge : bits - 1 + i ≥ bits - 1 := by omega
  have hsub : bits - 1 + i - (bits - 1) = i := by omega
  have hchi : c.testBit (bits - 1 + i) = false := testBit_lt_pow hc (by omega)
  simp [hge, hsub, hchi]

private theorem flatIndex_mod (bits w c : Nat) (hc : c < 2 ^ (bits - 1)) :
    flatIndex bits w c % 2 ^ (bits - 1) = c := by
  unfold flatIndex
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_mod_two_pow, Nat.testBit_or, Nat.testBit_shiftLeft]
  by_cases hi : i < bits - 1
  · have hnge : ¬ (i ≥ bits - 1) := by omega
    simp [hi, hnge]
  · have hchi : c.testBit i = false := testBit_lt_pow hc (by omega)
    simp [hi, hchi]

/-- `flatIndex` is injective over `(w, c)` for supported bit widths `bits ∈ {2, 3, 4, 5}`. -/
theorem flatIndex_injective (bits w1 w2 c1 c2 : Nat)
    (_hbits : bits ∈ [2, 3, 4, 5]) (_hw1 : w1 < 512) (_hw2 : w2 < 512)
    (hc1 : c1 < 2 ^ (bits - 1)) (hc2 : c2 < 2 ^ (bits - 1))
    (heq : flatIndex bits w1 c1 = flatIndex bits w2 c2) :
    w1 = w2 ∧ c1 = c2 := by
  constructor
  · have hw := congrArg (fun z => z >>> (bits - 1)) heq
    simpa [flatIndex_shiftRight bits w1 c1 hc1, flatIndex_shiftRight bits w2 c2 hc2] using hw
  · have hc := congrArg (fun z => z % 2 ^ (bits - 1)) heq
    simpa [flatIndex_mod bits w1 c1 hc1, flatIndex_mod bits w2 c2 hc2] using hc

/-- Every valid `(w, c)` pair maps inside `[0, 512 * 2 ^ (bits - 1))`. -/
theorem flatIndex_lt_tableSize (bits w c : Nat) (hw : w < 512) (hc : c < 2 ^ (bits - 1)) :
    flatIndex bits w c < 512 * 2 ^ (bits - 1) := by
  unfold flatIndex
  have h512 : 512 * 2 ^ (bits - 1) = 2 ^ (9 + (bits - 1)) := by
    rw [Nat.pow_add]
  rw [h512]
  apply Nat.or_lt_two_pow
  · rw [Nat.shiftLeft_eq, Nat.pow_add]
    exact Nat.mul_lt_mul_of_pos_right hw (Nat.two_pow_pos (bits - 1))
  · exact Nat.lt_of_lt_of_le hc (Nat.pow_le_pow_right (by omega) (by omega))

/-- For `bits ≤ 5`, `w < 512`, and `c < 2 ^ (bits - 1)`, `flatIndex` fits in positive signed `int16` (`< 32768`). -/
theorem flatIndex_fits_int16 (bits w c : Nat)
    (hbits : bits ≤ 5) (hw : w < 512) (hc : c < 2 ^ (bits - 1)) :
    flatIndex bits w c < 32768 := by
  have hlt := flatIndex_lt_tableSize bits w c hw hc
  have hpow : 2 ^ (bits - 1) ≤ 2 ^ 4 := Nat.pow_le_pow_right (by omega) (by omega)
  omega

theorem flatIndex_rowMajor (B w c : Nat) (hc : c < 2 ^ (B - 1)) :
    flatIndex B w c = w * 2 ^ (B - 1) + c := by
  rw [flatIndex, ← Nat.shiftLeft_add_eq_or_of_lt hc, Nat.shiftLeft_eq]

theorem flatIndex_injective_general (B w v c d : Nat) (hc : c < 2 ^ (B - 1))
    (hd : d < 2 ^ (B - 1)) (h : flatIndex B w c = flatIndex B v d) : w = v ∧ c = d := by
  exact ⟨(flatIndex_shiftRight B w c hc).symm.trans (h ▸ flatIndex_shiftRight B v d hd),
    (flatIndex_mod B w c hc).symm.trans (h ▸ flatIndex_mod B v d hd)⟩

abbrev Planes (B C : Nat) := Fin B → Fin ((C + 7) / 8) → BitVec 8

def packStart {C : Nat} (w : Fin C → BitVec 9) (hC : 0 < C) : BitVec 8 :=
  BitVec.ofNat 8 ((w ⟨0, hC⟩).toNat >>> 1)

private def packByte {C : Nat} (bit : Fin C → Bool) (b : Nat) : BitVec 8 :=
  let lanes := List.ofFn fun j : Fin 8 => if h : 8*b + j.val < C then bit ⟨_, h⟩ else false
  (BitVec.ofBoolListBE lanes).cast (by simp [lanes])

def packPlanes (B C : Nat) (w : Fin C → BitVec 9) (c : Fin C → Fin (2^(B-1))) : Planes B C :=
  fun p b => packByte (fun i => if p.val = 0 then (w i).getLsbD 0
    else (c i).val.testBit (p.val - 1)) b.val

private def planeStream {B C} (planes : Planes B C) (p b : Nat) : BitVec 8 :=
  if hp : p < B then if hb : b < (C+7)/8 then planes ⟨p,hp⟩ ⟨b,hb⟩ else 0 else 0

/-- Read the path byte pair at the column and assemble the choice with plane 1 least significant. -/
def unpackAt (B C : Nat) (start : BitVec 8) (planes : Planes B C) (i : Fin C) : Nat :=
  let choice := BitVec.ofBoolListLE (List.ofFn fun k : Fin (B-1) =>
    extractPathBit (planeStream planes (k.val+1)) i.val != 0)
  flatIndex B (tileWindow start (planeStream planes 0) (i.val/8) (i.val%8)) choice.toNat

private theorem readPacked {B C} (w : Fin C → BitVec 9) (c : Fin C → Fin (2^(B-1)))
    (i : Fin C) (p : Nat) (hp : p < B) :
    extractPathBit (planeStream (packPlanes B C w c) p) i.val =
      (if p = 0 then (w i).getLsbD 0 else (c i).val.testBit (p-1)).toNat := by
  have hb : i.val/8 < (C+7)/8 := by omega
  have hj : 7 - i.val%8 < 8 := by omega
  have hr : 8 - 1 - (7 - i.val%8) = i.val%8 := by omega
  have hi : 8*(i.val/8) + i.val%8 = i.val := by omega
  unfold extractPathBit
  rw [Nat.and_one_is_mod, Nat.shiftRight_eq_div_pow, ← Nat.toNat_testBit]
  apply congrArg Bool.toNat
  change (planeStream _ p _).getLsbD _ = _
  simp only [planeStream, hp, hb, ↓reduceDIte, packPlanes, packByte, BitVec.getLsbD_cast,
    BitVec.getLsbD_ofBoolListBE, List.length_ofFn, hj, decide_true, Bool.true_and, hr,
    List.getD, List.getElem?_ofFn, Nat.mod_lt _ (by decide : 0 < 8), Option.getD_some]
  simp [hi, i.isLt]

theorem unpack_pack_at (B C : Nat) (hB : B ∈ [2,3,4,5]) (hC : 0 < C)
    (w : Fin C → BitVec 9) (c : Fin C → Fin (2^(B-1)))
    (chain : ∀ i j : Fin C, j.val = i.val + 1 →
      (w j).toNat >>> 1 = ((w i).toNat &&& 255)) (i : Fin C) :
    unpackAt B C (packStart w hC) (packPlanes B C w c) i = flatIndex B (w i).toNat (c i).val := by
  have hpos : 0 < B := by simp at hB; omega
  let stream := planeStream (packPlanes B C w c) 0
  have bit (j : Fin C) : extractPathBit stream j.val = (w j).toNat % 2 := by
    rw [readPacked w c j 0 hpos]
    change ((w j).toNat.testBit 0).toNat = _
    rcases Nat.mod_two_eq_zero_or_one (w j).toNat with h | h <;> simp [h]
  have rejoin (x : Nat) : ((x >>> 1) <<< 1) ||| (x % 2) = x := by
    rw [← Nat.shiftLeft_add_eq_or_of_lt (by omega : x%2 < 2^1), Nat.shiftLeft_eq,
      Nat.shiftRight_eq_div_pow]; omega
  have seq (n : Nat) (hn : n < C) : seqWindow (packStart w hC) stream n = (w ⟨n,hn⟩).toNat := by
    induction n with
    | zero =>
      rw [seqWindow, bit ⟨0,hn⟩]
      have bound := (w ⟨0,hn⟩).isLt
      simp only [packStart, BitVec.toNat_ofNat, Nat.shiftRight_eq_div_pow] at *
      rw [Nat.mod_eq_of_lt (by omega)]
      exact rejoin _
    | succ n ih =>
      have hn' : n < C := by omega
      rw [seqWindow, ih hn', ← chain ⟨n,hn'⟩ ⟨n+1,hn⟩ rfl, bit ⟨n+1,hn⟩, rejoin]
  dsimp only [unpackAt]
  congr 1
  · rw [tileWindow_eq_seqWindow _ _ _ _ (by omega), show 8*(i.val/8)+i.val%8 = i.val by omega]
    exact seq _ i.isLt
  · apply Nat.eq_of_testBit_eq
    intro k
    change (BitVec.ofBoolListLE _).getLsbD k = _
    rw [BitVec.getLsbD_ofBoolListLE]
    by_cases hk : k < B-1
    · simp [List.getD, hk, readPacked w c i (k+1) (by omega)]
      cases (c i).val.testBit k <;> rfl
    · simp [List.getD, hk, testBit_lt_pow (c i).isLt (by omega : B-1 ≤ k)]

#print axioms flatIndex_rowMajor
#print axioms flatIndex_injective_general
#print axioms unpack_pack_at
#print axioms ungerboeck_flip_newest_interleaves
#print axioms tileWindow_eq_seqWindow
#print axioms flatIndex_injective
#print axioms flatIndex_lt_tableSize
#print axioms flatIndex_fits_int16

end SynHalo.TrellisBitplane
