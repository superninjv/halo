import Std
import SynHalo.TrellisBitplane
import SynHalo.ViterbiMonotonic
import SynHalo.ExactRDKnapsack

/-! Executable differential oracle (`lake exe synhalo-diffcheck`) exposing the exact
proved Lean 4.36.0 definitions (`packStart`, `packPlanes`, `unpackAt`, `flatIndex`,
`ungerboeckSubset`, `blockPath`, `hullGains`, `solveCounts`, `packedBytes`) over stdin/stdout
so Python/PyTorch/Triton runtime tests verify lockstep bit-for-bit parity against the proofs. -/
namespace SynHalo.DiffCheck

open SynHalo.TrellisBitplane
open SynHalo.ViterbiMonotonic
open SynHalo.ExactRDKnapsack

private def parseNat (s : String) : IO Nat :=
  match s.toNat? with
  | some n => pure n
  | none => throw <| IO.userError s!"expected Nat, got {repr s}"

private def parseInt (s : String) : IO Int :=
  match s.toInt? with
  | some n => pure n
  | none => throw <| IO.userError s!"expected Int, got {repr s}"

private def parseRat (s : String) : IO Rat := do
  match s.splitOn "/" with
  | [a] => return ((← parseInt a) : Rat)
  | [a, b] =>
    let num ← parseInt a
    let den ← parseNat b
    if den == 0 then
      throw <| IO.userError s!"zero denominator in {repr s}"
    return (num : Rat) / (den : Rat)
  | _ => throw <| IO.userError s!"expected Rat (a or a/b), got {repr s}"

private def fmtNatList (xs : List Nat) : String :=
  String.intercalate " " (xs.map toString)

private def fmtRat (r : Rat) : String :=
  s!"{r.num}/{r.den}"

private def runBitplane (args : List String) : IO Unit := do
  match args with
  | bStr :: cStr :: rest =>
    let bits ← parseNat bStr
    let cols ← parseNat cStr
    if hC : 0 < cols then
      if rest.length != 2 * cols then
        throw <| IO.userError s!"bitplane expected {2 * cols} values, got {rest.length}"
      let vals ← rest.mapM parseNat
      let wArr := (vals.take cols).toArray
      let cArr := (vals.drop cols).toArray
      let wFn : Fin cols → BitVec 9 := fun i => BitVec.ofNat 9 (wArr.getD i.val 0)
      let cBound := 2 ^ (bits - 1)
      if hBound : 0 < cBound then
        let cFn : Fin cols → Fin cBound := fun i =>
          let v := cArr.getD i.val 0
          ⟨v % cBound, Nat.mod_lt v hBound⟩
        let st := packStart wFn hC
        let planes := packPlanes bits cols wFn cFn
        let cBytes := (cols + 7) / 8
        let unpacked := (List.finRange cols).map fun i => unpackAt bits cols st planes i
        let flat := (List.finRange cols).map fun i => flatIndex bits (wFn i).toNat (cFn i).val
        let subsets := (List.finRange cols).map fun i => ungerboeckSubset (wFn i)
        IO.println s!"start {st.toNat}"
        for p in List.finRange bits do
          let bytes := (List.finRange cBytes).map fun b => (planes p b).toNat
          IO.println s!"plane {p.val} {fmtNatList bytes}"
        IO.println s!"unpacked {fmtNatList unpacked}"
        IO.println s!"flat {fmtNatList flat}"
        IO.println s!"subsets {fmtNatList subsets}"
      else
        throw <| IO.userError "invalid bit width"
    else
      throw <| IO.userError "cols must be positive"
  | _ => throw <| IO.userError "usage: bitplane <B> <C> <w_0..w_{C-1}> <c_0..c_{C-1}>"

private def runViterbi (args : List String) : IO Unit := do
  match args with
  | tStr :: startStr :: rest =>
    let T ← parseNat tStr
    let startInt ← parseInt startStr
    let startOpt : Option (Fin 256) ←
      if startInt < 0 then
        pure none
      else if h : startInt.toNat < 256 then
        pure (some ⟨startInt.toNat, h⟩)
      else
        throw <| IO.userError s!"start state out of [0,256): {startInt}"
    if rest.length != T * 512 then
      throw <| IO.userError s!"viterbi expected {T * 512} emissions, got {rest.length}"
    let flat ← rest.mapM parseNat
    let arr := flat.toArray
    let emit : Nat → Nat → Nat := fun t w => arr.getD (t * 512 + w) 0
    let p := blockPath startOpt emit T
    let endS := firstMinState (blockDP startOpt emit T)
    let ws := (pathWindows p.start p.bits).map BitVec.toNat
    let cost := pathCost 8 emit p
    IO.println s!"start {p.start}"
    IO.println s!"end {endS.val}"
    IO.println s!"cost {cost}"
    IO.println s!"bits {fmtNatList p.bits}"
    IO.println s!"windows {fmtNatList ws}"
  | _ => throw <| IO.userError "usage: viterbi <T> <start|-1> <T*512 emissions>"

private def runHull (args : List String) : IO Unit := do
  match args with
  | loStr :: hiStr :: rest =>
    let lo ← parseNat loStr
    let hi ← parseNat hiStr
    if hi < lo then
      throw <| IO.userError "hi must be >= lo"
    let expected := hi - lo + 1
    if rest.length != expected then
      throw <| IO.userError s!"hull expected {expected} distortion values, got {rest.length}"
    let ds ← rest.mapM parseRat
    let arr := ds.toArray
    let dFn : Nat → Rat := fun b => if b < lo then 0 else arr.getD (b - lo) 0
    let gains := hullGains dFn lo hi
    IO.println s!"gains {String.intercalate " " (gains.map fmtRat)}"
  | _ => throw <| IO.userError "usage: hull <lo> <hi> <d_lo..d_hi>"

private def runKnapsack (args : List String) : IO Unit := do
  match args with
  | budgetStr :: nGuStr :: rest =>
    let budget ← parseNat budgetStr
    let nGu ← parseNat nGuStr
    if rest.length < nGu then
      throw <| IO.userError "not enough gate-up gains"
    let gu ← (rest.take nGu).mapM parseRat
    let dn ← (rest.drop nGu).mapM parseRat
    let (kGu, kDn) := solveCounts gu dn budget
    IO.println s!"counts {kGu} {kDn}"
  | _ => throw <| IO.userError "usage: knapsack <budget> <n_gu> <gu_0..> <dn_0..>"

private def runPackedBytes (args : List String) : IO Unit := do
  match args with
  | [rStr, cStr, bStr] =>
    let r ← parseNat rStr
    let c ← parseNat cStr
    let b ← parseNat bStr
    IO.println s!"bytes {packedBytes r c b}"
  | _ => throw <| IO.userError "usage: packed_bytes <rows> <cols> <bits>"

private def dispatchLine (line : String) : IO Unit := do
  let toks := line.trimAscii.toString.splitOn " " |>.filter (· != "")
  match toks with
  | [] => pure ()
  | "bitplane" :: rest => runBitplane rest
  | "viterbi" :: rest => runViterbi rest
  | "hull" :: rest => runHull rest
  | "knapsack" :: rest => runKnapsack rest
  | "packed_bytes" :: rest => runPackedBytes rest
  | cmd :: _ => throw <| IO.userError s!"unknown command: {cmd}"

end SynHalo.DiffCheck

def main (args : List String) : IO Unit := do
  if !args.isEmpty then
    SynHalo.DiffCheck.dispatchLine (String.intercalate " " args)
  else
    let stdin ← IO.getStdin
    let content ← stdin.readToEnd
    for line in content.splitOn "\n" do
      let trimmed := line.trimAscii.toString
      if !trimmed.isEmpty then
        SynHalo.DiffCheck.dispatchLine trimmed
