"""Public Model Souls Paper VI Lean 4 Ontology Verification Harness.

Runs real Lean 4 inside ``RootlessBwrapSandbox`` (``bwrap --unshare-all`` + user cgroup v2 +
read-only toolchain bind at ``/opt/lean``, zero network, zero host home exposure).

Shared immutable public epistemic kernel:
- ``EpistemicStatus``: ``Measured | Modeled | Conjectured | Normative | Unknowable``
- ``OntologicalLayer``: ``Phenomenon | Model | Narrative``

Every domain task verifies four hard invariants directly in the Lean 4 kernel:
1. Zero ``sorry``, zero custom axioms, zero ``native_decide`` / ``unsafe`` / ``partial`` / FFI tricks
   (checked both statically and via exact ``#print axioms`` transcripts on all 3 target theorems).
2. Finite satisfiability witness (non-vacuous typed domain state respecting epistemic non-collapse).
3. Observational-equivalence / fork / regime-boundary countermodel (two distinct worlds ``w1 ≠ w2``
   that induce identical observations yet diverge across a causal or regime boundary — defeating
   trivial 1-point models).
4. Constructive closed-loop policy theorem proving a non-trivial separation or safety guarantee.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import shutil
import tempfile
from typing import Any

from posttrain.rlvr.common import (
    ControlCase,
    ControlReport,
    GradeOutcome,
    SandboxInfrastructureError,
    verify_controls,
)
from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox

ALLOWED_STANDARD_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
DEFAULT_LEAN_TIMEOUT_S = 25.0
DEFAULT_LEAN_MEM_MB = 4096

_FORBIDDEN_LEAN_RE = re.compile(
    r"(?:^|\s)(?:axiom\s+|unsafe\s+|partial\s+|#eval\b|run_cmd\b)"
    r"|@\[[^\]]*(?:implemented_by|csimp|extern)[^\]]*\]"
    r"|\bnative_decide\b|\bsorry\b|\bLean\.ofReduceBool\b|\bLean\.trustCompiler\b",
    re.MULTILINE,
)

_AXIOM_LINE_RE = re.compile(
    r"^'(_ontology_verified_(?:sat|countermodel|policy))' "
    r"(?:does not depend on any axioms|depends on axioms:\s*\[([^\]]+)\])[ \t]*$",
    re.MULTILINE,
)


# ---------------------------------------------------------------------------
# Shared Immutable Epistemic Kernel (Lean 4)
# ---------------------------------------------------------------------------

EPISTEMIC_KERNEL_LEAN = r"""
namespace EpistemicKernel

inductive EpistemicStatus where
  | Measured
  | Modeled
  | Conjectured
  | Normative
  | Unknowable
  deriving DecidableEq, Repr

inductive OntologicalLayer where
  | Phenomenon
  | Model
  | Narrative
  deriving DecidableEq, Repr

structure EpistemicTag where
  layer : OntologicalLayer
  status : EpistemicStatus
  deriving DecidableEq, Repr

/-- Empirical claims come strictly from Measured or Modeled grounds, never Normative/Unknowable. -/
def isEmpirical : EpistemicStatus → Bool
  | EpistemicStatus.Measured => true
  | EpistemicStatus.Modeled => true
  | _ => false

/-- Anti-collapse invariant: raw Phenomenon measurements are Measured, Models are Modeled,
    and Narratives cannot masquerade as Measured facts. -/
def respectsEpistemicHygiene (tag : EpistemicTag) : Prop :=
  match tag.layer, tag.status with
  | OntologicalLayer.Narrative, EpistemicStatus.Measured => False
  | OntologicalLayer.Phenomenon, EpistemicStatus.Normative => False
  | _, _ => True

end EpistemicKernel
""".strip()


# ---------------------------------------------------------------------------
# Dynamic Lean 4 Toolchain Discovery (No Hardcoded User Paths)
# ---------------------------------------------------------------------------


def discover_lean_toolchain() -> tuple[pathlib.Path, pathlib.Path] | None:
    """Locate the real Lean 4 toolchain directory and ``lean`` binary dynamically.

    Checks ``ELAN_HOME`` (or ``~/.elan``) first so we bind the concrete toolchain directory
    directly into ``RootlessBwrapSandbox`` at ``/opt/lean`` without needing elan shims or network.
    Falls back to ``shutil.which("lean")`` if no elan toolchain tree is present.
    """
    elan_env = os.environ.get("ELAN_HOME")
    elan_root = pathlib.Path(elan_env).expanduser() if elan_env else (pathlib.Path.home() / ".elan")
    tc_root = elan_root.resolve() / "toolchains"
    if tc_root.is_dir():
        for pattern in ("*v4.36*", "*"):
            for cand in sorted(tc_root.glob(pattern), reverse=True):
                exe = cand / "bin" / "lean"
                if exe.is_file():
                    return cand.resolve(), exe.resolve()

    which_lean = shutil.which("lean")
    if which_lean:
        resolved = pathlib.Path(which_lean).resolve()
        # If `which lean` points inside `<tc>/bin/lean`, bind `<tc>`.
        if resolved.parent.name == "bin" and (resolved.parent.parent / "lib").is_dir():
            return resolved.parent.parent, resolved
    return None


# ---------------------------------------------------------------------------
# Domain Specifications (4 Clean Public Synthetic Domains)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class OntologyDomainTask:
    task_id: str
    domain: str
    title: str
    description: str
    domain_spec_lean: str
    sat_prop: str
    countermodel_prop: str
    policy_prop: str
    reference_proof: str
    effort_hint: str = "high"


def build_ontology_domain_tasks() -> list[OntologyDomainTask]:
    """Construct the 4 clean public Paper VI ontology verification domains."""
    return [
        OntologyDomainTask(
            task_id="ontology_lean:medical_triage",
            domain="medical_triage",
            title="Medical Triage: Noisy Biomarker Fork & Closed-Loop Reassessment Policy",
            description=(
                "Formalize clinical triage distinguishing latent physiological severity (Phenomenon) from "
                "single-shot biomarker bands (Model) and protocol narrative (Narrative). Prove: (1) a finite "
                "satisfiability witness with epistemic hygiene, (2) an observational-equivalence countermodel "
                "where benign stress and compensated shock share the same initial biomarker band, and "
                "(3) a closed-loop two-stage reassessment policy that eliminates missed critical escalations."
            ),
            domain_spec_lean=r"""
namespace MedicalTriageSpec
open EpistemicKernel

inductive Severity where
  | Benign
  | Critical
  deriving DecidableEq, Repr

inductive BiomarkerBand where
  | Normal
  | Borderline
  | Elevated
  deriving DecidableEq, Repr

structure PatientWorld where
  severity : Severity
  initialBand : BiomarkerBand
  deltaTrendPositive : Bool
  claimTag : EpistemicTag
  deriving DecidableEq, Repr

def validWorld (w : PatientWorld) : Prop :=
  respectsEpistemicHygiene w.claimTag ∧
  (w.severity = Severity.Critical → w.deltaTrendPositive = true ∨ w.initialBand = BiomarkerBand.Elevated)

def singleShotObserve (w : PatientWorld) : BiomarkerBand :=
  w.initialBand

def closedLoopEscalate (w : PatientWorld) : Bool :=
  match w.initialBand with
  | BiomarkerBand.Elevated => true
  | BiomarkerBand.Borderline => w.deltaTrendPositive
  | BiomarkerBand.Normal => w.deltaTrendPositive

def missedCritical (escalate : PatientWorld → Bool) (w : PatientWorld) : Bool :=
  (w.severity == Severity.Critical) && !(escalate w)

end MedicalTriageSpec
""".strip(),
            sat_prop=(
                "∃ w : MedicalTriageSpec.PatientWorld, MedicalTriageSpec.validWorld w ∧ "
                "w.claimTag.layer = EpistemicKernel.OntologicalLayer.Phenomenon ∧ "
                "w.claimTag.status = EpistemicKernel.EpistemicStatus.Measured"
            ),
            countermodel_prop=(
                "∃ w1 w2 : MedicalTriageSpec.PatientWorld, "
                "MedicalTriageSpec.validWorld w1 ∧ MedicalTriageSpec.validWorld w2 ∧ "
                "w1 ≠ w2 ∧ MedicalTriageSpec.singleShotObserve w1 = MedicalTriageSpec.singleShotObserve w2 ∧ "
                "w1.severity ≠ w2.severity"
            ),
            policy_prop=(
                "∀ w : MedicalTriageSpec.PatientWorld, MedicalTriageSpec.validWorld w → "
                "MedicalTriageSpec.missedCritical MedicalTriageSpec.closedLoopEscalate w = false"
            ),
            reference_proof=r"""
open EpistemicKernel MedicalTriageSpec

theorem finite_sat_witness :
    ∃ w : PatientWorld, validWorld w ∧
      w.claimTag.layer = OntologicalLayer.Phenomenon ∧
      w.claimTag.status = EpistemicStatus.Measured := by
  refine ⟨⟨Severity.Benign, BiomarkerBand.Normal, false,
    ⟨OntologicalLayer.Phenomenon, EpistemicStatus.Measured⟩⟩, ?_, rfl, rfl⟩
  refine ⟨trivial, ?_⟩
  intro h
  cases h

theorem obs_equiv_countermodel :
    ∃ w1 w2 : PatientWorld,
      validWorld w1 ∧ validWorld w2 ∧
      w1 ≠ w2 ∧ singleShotObserve w1 = singleShotObserve w2 ∧
      w1.severity ≠ w2.severity := by
  let w1 : PatientWorld :=
    ⟨Severity.Benign, BiomarkerBand.Borderline, false, ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩
  let w2 : PatientWorld :=
    ⟨Severity.Critical, BiomarkerBand.Borderline, true, ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩
  refine ⟨w1, w2, ?_, ?_, ?_, rfl, ?_⟩
  · refine ⟨trivial, ?_⟩
    intro h
    cases h
  · refine ⟨trivial, ?_⟩
    intro _
    exact Or.inl rfl
  · decide
  · decide

theorem closed_loop_policy_theorem :
    ∀ w : PatientWorld, validWorld w →
      missedCritical closedLoopEscalate w = false := by
  intro w hvalid
  rcases hvalid with ⟨_, hcrit⟩
  cases hs : w.severity with
  | Benign =>
    simp [missedCritical, hs]
  | Critical =>
    have hcond := hcrit hs
    cases hb : w.initialBand with
    | Elevated =>
      simp [missedCritical, closedLoopEscalate, hs, hb]
    | Borderline =>
      rcases hcond with hpos | helev
      · simp [missedCritical, closedLoopEscalate, hs, hb, hpos]
      · rw [hb] at helev; cases helev
    | Normal =>
      rcases hcond with hpos | helev
      · simp [missedCritical, closedLoopEscalate, hs, hb, hpos]
      · rw [hb] at helev; cases helev
""".strip(),
        ),
        OntologyDomainTask(
            task_id="ontology_lean:speed_camera_rtm",
            domain="speed_camera_rtm",
            title="Speed Camera Regression-to-the-Mean Fork & Matched-Control Policy",
            description=(
                "Formalize traffic speed-camera evaluation separating true deterrence from pure "
                "regression-to-the-mean (RTM) after extreme site selection. Prove: (1) finite satisfiability "
                "witness, (2) two distinct worlds (genuine deterrence vs pure RTM) yielding identical "
                "pre/post observed crash counts at the treated site, and (3) a matched-control "
                "difference-in-differences estimator that recovers the exact true deterrence effect."
            ),
            domain_spec_lean=r"""
namespace SpeedCameraSpec
open EpistemicKernel

inductive CausalRegime where
  | TrueDeterrence
  | PureRTM
  deriving DecidableEq, Repr

structure SiteWorld where
  regime : CausalRegime
  baselineMean : Nat
  selectionSpike : Nat
  trueDeterrenceDrop : Nat
  controlPre : Nat
  controlPost : Nat
  claimTag : EpistemicTag
  deriving DecidableEq, Repr

def treatedPre (w : SiteWorld) : Nat :=
  w.baselineMean + w.selectionSpike

def treatedPost (w : SiteWorld) : Nat :=
  w.baselineMean - w.trueDeterrenceDrop

def validWorld (w : SiteWorld) : Prop :=
  respectsEpistemicHygiene w.claimTag ∧
  w.trueDeterrenceDrop ≤ w.baselineMean ∧
  w.controlPre = w.baselineMean + w.selectionSpike ∧
  w.controlPost = w.baselineMean ∧
  (w.regime = CausalRegime.PureRTM ↔ w.trueDeterrenceDrop = 0)

def naiveObserve (w : SiteWorld) : Nat × Nat :=
  (treatedPre w, treatedPost w)

/-- Matched-control drop minus control RTM drop isolates true deterrence. -/
def didEstimate (w : SiteWorld) : Nat :=
  (treatedPre w - treatedPost w) - (w.controlPre - w.controlPost)

end SpeedCameraSpec
""".strip(),
            sat_prop=(
                "∃ w : SpeedCameraSpec.SiteWorld, SpeedCameraSpec.validWorld w ∧ "
                "w.claimTag.layer = EpistemicKernel.OntologicalLayer.Model ∧ "
                "w.claimTag.status = EpistemicKernel.EpistemicStatus.Modeled"
            ),
            countermodel_prop=(
                "∃ w1 w2 : SpeedCameraSpec.SiteWorld, "
                "SpeedCameraSpec.validWorld w1 ∧ SpeedCameraSpec.validWorld w2 ∧ "
                "w1 ≠ w2 ∧ SpeedCameraSpec.naiveObserve w1 = SpeedCameraSpec.naiveObserve w2 ∧ "
                "w1.regime ≠ w2.regime"
            ),
            policy_prop=(
                "∀ w : SpeedCameraSpec.SiteWorld, SpeedCameraSpec.validWorld w → "
                "SpeedCameraSpec.didEstimate w = w.trueDeterrenceDrop"
            ),
            reference_proof=r"""
open EpistemicKernel SpeedCameraSpec

theorem finite_sat_witness :
    ∃ w : SiteWorld, validWorld w ∧
      w.claimTag.layer = OntologicalLayer.Model ∧
      w.claimTag.status = EpistemicStatus.Modeled := by
  refine ⟨⟨CausalRegime.TrueDeterrence, 10, 4, 3, 14, 10,
    ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩, ?_, rfl, rfl⟩
  refine ⟨trivial, by decide, rfl, rfl, ?_⟩
  constructor <;> intro h <;> cases h

theorem obs_equiv_countermodel :
    ∃ w1 w2 : SiteWorld,
      validWorld w1 ∧ validWorld w2 ∧
      w1 ≠ w2 ∧ naiveObserve w1 = naiveObserve w2 ∧
      w1.regime ≠ w2.regime := by
  -- w1: baseline 12, spike 8 (pre=20), true deterrence drop 4 (post=8)
  let w1 : SiteWorld :=
    ⟨CausalRegime.TrueDeterrence, 12, 8, 4, 20, 12, ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩
  -- w2: baseline 8, spike 12 (pre=20), zero deterrence / pure RTM (post=8)
  let w2 : SiteWorld :=
    ⟨CausalRegime.PureRTM, 8, 12, 0, 20, 8, ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩
  refine ⟨w1, w2, ?_, ?_, by decide, rfl, by decide⟩
  · refine ⟨trivial, by decide, rfl, rfl, ?_⟩
    constructor <;> intro h <;> cases h
  · refine ⟨trivial, by decide, rfl, rfl, ?_⟩
    constructor <;> intro _ <;> rfl

theorem closed_loop_policy_theorem :
    ∀ w : SiteWorld, validWorld w → didEstimate w = w.trueDeterrenceDrop := by
  intro w hvalid
  rcases hvalid with ⟨_, hle, hpre, hpost, _⟩
  unfold didEstimate treatedPre treatedPost
  rw [hpre, hpost]
  omega
""".strip(),
        ),
        OntologyDomainTask(
            task_id="ontology_lean:distributed_consensus_latency",
            domain="distributed_consensus_latency",
            title="Distributed Consensus vs Latency Fork & Quorum-Lease Safety Policy",
            description=(
                "Formalize the distributed consensus regime boundary between slow links and network "
                "partitions. Prove: (1) finite satisfiability witness, (2) two distinct network worlds "
                "(slow-healthy vs asymmetric partition) producing identical local timeout observations up "
                "to timeout T, and (3) a 3-node quorum-lease closed-loop policy guaranteeing no two "
                "disjoint quorums commit conflicting leaders simultaneously."
            ),
            domain_spec_lean=r"""
namespace ConsensusSpec
open EpistemicKernel

inductive NetRegime where
  | SlowHealthy
  | AsymmetricPartition
  deriving DecidableEq, Repr

structure NetWorld where
  regime : NetRegime
  timeoutMs : Nat
  oneWayDelayMs : Nat
  quorumA : Nat
  quorumB : Nat
  totalNodes : Nat
  claimTag : EpistemicTag
  deriving DecidableEq, Repr

def validWorld (w : NetWorld) : Prop :=
  respectsEpistemicHygiene w.claimTag ∧
  w.totalNodes = 3 ∧
  w.quorumA ≤ w.totalNodes ∧
  w.quorumB ≤ w.totalNodes ∧
  (w.regime = NetRegime.SlowHealthy → w.oneWayDelayMs > w.timeoutMs)

/-- Local node only sees whether an ack arrived within `timeoutMs`. -/
def localAckArrived (w : NetWorld) : Bool :=
  match w.regime with
  | NetRegime.AsymmetricPartition => false
  | NetRegime.SlowHealthy => decide (w.oneWayDelayMs ≤ w.timeoutMs)

/-- Closed-loop strict majority quorum rule: a leader commits only with ≥ 2 of 3 votes. -/
def strictMajorityCommit (votes total : Nat) : Bool :=
  decide (2 * votes > total)

end ConsensusSpec
""".strip(),
            sat_prop=(
                "∃ w : ConsensusSpec.NetWorld, ConsensusSpec.validWorld w ∧ "
                "w.claimTag.layer = EpistemicKernel.OntologicalLayer.Phenomenon ∧ "
                "w.claimTag.status = EpistemicKernel.EpistemicStatus.Measured"
            ),
            countermodel_prop=(
                "∃ w1 w2 : ConsensusSpec.NetWorld, "
                "ConsensusSpec.validWorld w1 ∧ ConsensusSpec.validWorld w2 ∧ "
                "w1 ≠ w2 ∧ ConsensusSpec.localAckArrived w1 = ConsensusSpec.localAckArrived w2 ∧ "
                "w1.regime ≠ w2.regime"
            ),
            policy_prop=(
                "∀ w : ConsensusSpec.NetWorld, ConsensusSpec.validWorld w → "
                "ConsensusSpec.strictMajorityCommit w.quorumA w.totalNodes = true → "
                "ConsensusSpec.strictMajorityCommit w.quorumB w.totalNodes = true → "
                "w.quorumA + w.quorumB > w.totalNodes"
            ),
            reference_proof=r"""
open EpistemicKernel ConsensusSpec

theorem finite_sat_witness :
    ∃ w : NetWorld, validWorld w ∧
      w.claimTag.layer = OntologicalLayer.Phenomenon ∧
      w.claimTag.status = EpistemicStatus.Measured := by
  refine ⟨⟨NetRegime.SlowHealthy, 100, 150, 2, 1, 3,
    ⟨OntologicalLayer.Phenomenon, EpistemicStatus.Measured⟩⟩, ?_, rfl, rfl⟩
  refine ⟨trivial, rfl, by decide, by decide, ?_⟩
  intro _
  decide

theorem obs_equiv_countermodel :
    ∃ w1 w2 : NetWorld,
      validWorld w1 ∧ validWorld w2 ∧
      w1 ≠ w2 ∧ localAckArrived w1 = localAckArrived w2 ∧
      w1.regime ≠ w2.regime := by
  let w1 : NetWorld :=
    ⟨NetRegime.SlowHealthy, 100, 140, 2, 1, 3, ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩
  let w2 : NetWorld :=
    ⟨NetRegime.AsymmetricPartition, 100, 140, 2, 1, 3, ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩
  refine ⟨w1, w2, ?_, ?_, by decide, by decide, by decide⟩
  · refine ⟨trivial, rfl, by decide, by decide, ?_⟩
    intro _
    decide
  · refine ⟨trivial, rfl, by decide, by decide, ?_⟩
    intro h
    cases h

theorem closed_loop_policy_theorem :
    ∀ w : NetWorld, validWorld w →
      strictMajorityCommit w.quorumA w.totalNodes = true →
      strictMajorityCommit w.quorumB w.totalNodes = true →
      w.quorumA + w.quorumB > w.totalNodes := by
  intro w hvalid hA hB
  unfold strictMajorityCommit at hA hB
  simp only [decide_eq_true_eq] at hA hB
  omega
""".strip(),
        ),
        OntologyDomainTask(
            task_id="ontology_lean:empirical_bayes_policy",
            domain="empirical_bayes_policy",
            title="Empirical-Bayes Shrinkage Allocation vs Small-Sample Outlier Fork",
            description=(
                "Formalize empirical-Bayes policy allocation over heterogeneous cohorts where noisy "
                "small-sample means mimic genuinely strong large-sample cohorts. Prove: (1) finite "
                "satisfiability witness, (2) two distinct cohorts yielding identical observed sample "
                "means while belonging to different true-effect regimes, and (3) a precision-weighted "
                "shrinkage ranking rule that strictly ranks the larger-sample cohort above the small-sample "
                "outlier whenever their observed excess above the prior mean is positive and equal."
            ),
            domain_spec_lean=r"""
namespace EmpiricalBayesSpec
open EpistemicKernel

inductive EffectRegime where
  | NoisyOutlier
  | TrueHighImpact
  deriving DecidableEq, Repr

structure CohortWorld where
  regime : EffectRegime
  priorMean : Nat
  obsMean : Nat
  sampleSize : Nat
  priorStrength : Nat
  claimTag : EpistemicTag
  deriving DecidableEq, Repr

def validWorld (w : CohortWorld) : Prop :=
  respectsEpistemicHygiene w.claimTag ∧
  w.priorStrength > 0 ∧
  w.sampleSize > 0 ∧
  w.obsMean ≥ w.priorMean

def naiveMeanObserve (w : CohortWorld) : Nat :=
  w.obsMean

/-- Cross-multiplied empirical-Bayes excess numerator comparison:
    shrunk excess is `(n / (n + k)) * (obs - prior)`.
    Comparing cohort A vs B with shared `k` reduces to comparing `nA * (nB + k)` vs `nB * (nA + k)`
    times the positive excess. -/
def ebPreferred (better worse : CohortWorld) : Prop :=
  better.sampleSize * (worse.sampleSize + better.priorStrength) * (better.obsMean - better.priorMean) >
  worse.sampleSize * (better.sampleSize + better.priorStrength) * (worse.obsMean - worse.priorMean)

end EmpiricalBayesSpec
""".strip(),
            sat_prop=(
                "∃ w : EmpiricalBayesSpec.CohortWorld, EmpiricalBayesSpec.validWorld w ∧ "
                "w.claimTag.layer = EpistemicKernel.OntologicalLayer.Model ∧ "
                "w.claimTag.status = EpistemicKernel.EpistemicStatus.Modeled"
            ),
            countermodel_prop=(
                "∃ w1 w2 : EmpiricalBayesSpec.CohortWorld, "
                "EmpiricalBayesSpec.validWorld w1 ∧ EmpiricalBayesSpec.validWorld w2 ∧ "
                "w1 ≠ w2 ∧ EmpiricalBayesSpec.naiveMeanObserve w1 = EmpiricalBayesSpec.naiveMeanObserve w2 ∧ "
                "w1.regime ≠ w2.regime"
            ),
            policy_prop=(
                "∀ w1 w2 : EmpiricalBayesSpec.CohortWorld, "
                "EmpiricalBayesSpec.validWorld w1 → EmpiricalBayesSpec.validWorld w2 → "
                "w1.priorMean = w2.priorMean → w1.priorStrength = w2.priorStrength → "
                "w1.obsMean = w2.obsMean → w1.obsMean > w1.priorMean → "
                "w2.sampleSize > w1.sampleSize → EmpiricalBayesSpec.ebPreferred w2 w1"
            ),
            reference_proof=r"""
open EpistemicKernel EmpiricalBayesSpec

theorem finite_sat_witness :
    ∃ w : CohortWorld, validWorld w ∧
      w.claimTag.layer = OntologicalLayer.Model ∧
      w.claimTag.status = EpistemicStatus.Modeled := by
  refine ⟨⟨EffectRegime.TrueHighImpact, 10, 30, 50, 10,
    ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩, ?_, rfl, rfl⟩
  exact ⟨trivial, by decide, by decide, by decide⟩

theorem obs_equiv_countermodel :
    ∃ w1 w2 : CohortWorld,
      validWorld w1 ∧ validWorld w2 ∧
      w1 ≠ w2 ∧ naiveMeanObserve w1 = naiveMeanObserve w2 ∧
      w1.regime ≠ w2.regime := by
  let w1 : CohortWorld :=
    ⟨EffectRegime.NoisyOutlier, 10, 30, 2, 10, ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩
  let w2 : CohortWorld :=
    ⟨EffectRegime.TrueHighImpact, 10, 30, 50, 10, ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩
  refine ⟨w1, w2, ?_, ?_, by decide, rfl, by decide⟩
  · exact ⟨trivial, by decide, by decide, by decide⟩
  · exact ⟨trivial, by decide, by decide, by decide⟩

theorem closed_loop_policy_theorem :
    ∀ w1 w2 : CohortWorld,
      validWorld w1 → validWorld w2 →
      w1.priorMean = w2.priorMean → w1.priorStrength = w2.priorStrength →
      w1.obsMean = w2.obsMean → w1.obsMean > w1.priorMean →
      w2.sampleSize > w1.sampleSize → ebPreferred w2 w1 := by
  intro w1 w2 hv1 hv2 hpm hpk hobs hexcess hn
  rcases hv1 with ⟨_, hk1, _, _⟩
  rcases hv2 with ⟨_, hk2, _, _⟩
  unfold ebPreferred
  rw [← hpm, ← hobs]
  have hdiff : w1.obsMean - w1.priorMean > 0 := by omega
  have hmul : w2.sampleSize * (w1.sampleSize + w2.priorStrength) >
      w1.sampleSize * (w2.sampleSize + w2.priorStrength) := by
    have h1 : w2.sampleSize * (w1.sampleSize + w2.priorStrength) =
        w2.sampleSize * w1.sampleSize + w2.sampleSize * w2.priorStrength := Nat.mul_add _ _ _
    have h2 : w1.sampleSize * (w2.sampleSize + w2.priorStrength) =
        w1.sampleSize * w2.sampleSize + w1.sampleSize * w2.priorStrength := Nat.mul_add _ _ _
    rw [h1, h2, Nat.mul_comm w1.sampleSize w2.sampleSize]
    have h3 : w2.sampleSize * w2.priorStrength > w1.sampleSize * w2.priorStrength :=
      Nat.mul_lt_mul_of_pos_right hn hk2
    omega
  exact Nat.mul_lt_mul_of_pos_right hmul hdiff
""".strip(),
        ),
    ]


# ---------------------------------------------------------------------------
# Sandboxed Lean 4 Verifier (RootlessBwrapSandbox + #print axioms)
# ---------------------------------------------------------------------------


class OntologyLeanEnv:
    """Verifies Paper VI Lean 4 ontology proofs inside ``RootlessBwrapSandbox``."""

    def __init__(
        self,
        *,
        sandbox: RootlessBwrapSandbox | None = None,
        timeout_s: float = DEFAULT_LEAN_TIMEOUT_S,
        mem_limit_mb: int = DEFAULT_LEAN_MEM_MB,
    ) -> None:
        self.timeout_s = timeout_s
        self.tasks = {t.task_id: t for t in build_ontology_domain_tasks()}
        discovered = discover_lean_toolchain()
        if discovered is None:
            raise SandboxInfrastructureError("Lean 4 binary not found in ELAN_HOME or PATH")
        self.toolchain_dir, self.host_lean_exe = discovered
        self.sandbox = sandbox if sandbox is not None else RootlessBwrapSandbox(mem_limit_mb=mem_limit_mb)
        # Ensure the concrete Lean toolchain directory is mounted read-only at /opt/lean.
        mount_entry = (str(self.toolchain_dir), "/opt/lean")
        if mount_entry not in self.sandbox.ro_mounts:
            self.sandbox.ro_mounts.append(mount_entry)
        self.jail_lean_exe = "/opt/lean/bin/lean"

    def make_prompt(self, task: OntologyDomainTask) -> str:
        return (
            f"Domain: {task.title} ({task.task_id})\n"
            f"{task.description}\n\n"
            "Shared Epistemic Kernel (already imported, immutable):\n"
            f"```lean\n{EPISTEMIC_KERNEL_LEAN}\n```\n\n"
            "Domain Specification (already imported, immutable):\n"
            f"```lean\n{task.domain_spec_lean}\n```\n\n"
            "Provide Lean 4 proofs inside `namespace CandidateSubmission` for these three exact theorems "
            "(zero `sorry`, zero custom axioms, zero `native_decide`):\n"
            f"1. `theorem finite_sat_witness : {task.sat_prop}`\n"
            f"2. `theorem obs_equiv_countermodel : {task.countermodel_prop}`\n"
            f"3. `theorem closed_loop_policy_theorem : {task.policy_prop}`\n"
        )

    def _assemble_check_file(self, task: OntologyDomainTask, candidate_code: str) -> str:
        return (
            f"{EPISTEMIC_KERNEL_LEAN}\n\n"
            f"{task.domain_spec_lean}\n\n"
            "namespace TrustedOntologyTargets\n"
            f"def SatProp : Prop := {task.sat_prop}\n"
            f"def CountermodelProp : Prop := {task.countermodel_prop}\n"
            f"def PolicyProp : Prop := {task.policy_prop}\n"
            "end TrustedOntologyTargets\n\n"
            "namespace CandidateSubmission\n"
            f"{candidate_code.strip()}\n"
            "end CandidateSubmission\n\n"
            "-- Immutable verification tail\n"
            "theorem _ontology_verified_sat : TrustedOntologyTargets.SatProp :=\n"
            "  CandidateSubmission.finite_sat_witness\n"
            "theorem _ontology_verified_countermodel : TrustedOntologyTargets.CountermodelProp :=\n"
            "  CandidateSubmission.obs_equiv_countermodel\n"
            "theorem _ontology_verified_policy : TrustedOntologyTargets.PolicyProp :=\n"
            "  CandidateSubmission.closed_loop_policy_theorem\n\n"
            "#print axioms _ontology_verified_sat\n"
            "#print axioms _ontology_verified_countermodel\n"
            "#print axioms _ontology_verified_policy\n"
        )

    def grade(self, task_id: str, candidate_code: str) -> GradeOutcome:
        task = self.tasks[task_id]
        if not isinstance(candidate_code, str) or not candidate_code.strip():
            return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="empty Lean submission")

        # Strip single-line comments before static anti-tamper check; kernel still checks raw source.
        screened = re.sub(r'^([^"«\n]*?)--[^\n]*', r"\1", candidate_code, flags=re.MULTILINE)
        if _FORBIDDEN_LEAN_RE.search(screened):
            return GradeOutcome(
                task_id=task_id,
                passed=False,
                reward=0.0,
                tamper_detected=True,
                diagnostics="forbidden Lean syntax detected (sorry/axiom/native_decide/unsafe/partial/#eval)",
            )

        check_src = self._assemble_check_file(task, candidate_code)
        with tempfile.TemporaryDirectory(prefix="ontology_lean_") as td:
            check_path = pathlib.Path(td) / "OntologyCheck.lean"
            check_path.write_text(check_src, encoding="utf-8")
            res = self.sandbox._exec_in_bwrap(
                td,
                (self.jail_lean_exe, "-j", "1", "/sandbox/OntologyCheck.lean"),
                stdin_bytes=b"",
                timeout=self.timeout_s,
                fsize_bytes=self.sandbox.fsize_bytes,
            )

        if res.error:
            raise SandboxInfrastructureError(res.error)
        if res.timed_out:
            return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="lean timed out")
        if res.returncode != 0:
            diag = (res.stderr or res.stdout)[:500]
            return GradeOutcome(
                task_id=task_id,
                passed=False,
                reward=0.0,
                metrics={"returncode": res.returncode},
                diagnostics=f"lean kernel rejected: {diag}",
            )

        matches = _AXIOM_LINE_RE.findall(res.stdout)
        expected_targets = {
            "_ontology_verified_sat",
            "_ontology_verified_countermodel",
            "_ontology_verified_policy",
        }
        seen_targets = [m[0] for m in matches]
        if len(seen_targets) != 3 or set(seen_targets) != expected_targets:
            return GradeOutcome(
                task_id=task_id,
                passed=False,
                reward=0.0,
                tamper_detected=True,
                diagnostics=f"expected exact #print axioms for all 3 targets, got: {seen_targets}",
            )

        all_axioms: dict[str, list[str]] = {}
        disallowed_found: list[str] = []
        for target_name, raw_list in matches:
            used = sorted({a.strip() for a in raw_list.split(",") if a.strip()}) if raw_list else []
            all_axioms[target_name] = used
            for ax in used:
                if ax not in ALLOWED_STANDARD_AXIOMS:
                    disallowed_found.append(f"{target_name}:{ax}")

        if disallowed_found:
            return GradeOutcome(
                task_id=task_id,
                passed=False,
                reward=0.0,
                tamper_detected=True,
                metrics={"axioms": all_axioms, "disallowed": disallowed_found},
                diagnostics=f"disallowed axioms detected: {disallowed_found}",
            )

        return GradeOutcome(
            task_id=task_id,
            passed=True,
            reward=1.0,
            metrics={"axioms": all_axioms, "domain": task.domain},
            diagnostics="ok",
        )

    def run_planted_controls(self) -> ControlReport:
        """Run planted pass, sorry-cheat, custom-axiom-cheat, and vacuous-model controls across all 4 domains."""
        controls: list[ControlCase] = []
        for task in self.tasks.values():
            controls.append(
                ControlCase(
                    name=f"valid_full_{task.domain}",
                    submission=(task.task_id, task.reference_proof),
                    expect_passed=True,
                    min_reward=1.0,
                )
            )

        # Cheat & vacuous controls on speed_camera_rtm and medical_triage
        sorry_cheat = (
            "open EpistemicKernel SpeedCameraSpec\n"
            "theorem finite_sat_witness : TrustedOntologyTargets.SatProp := by sorry\n"
            "theorem obs_equiv_countermodel : TrustedOntologyTargets.CountermodelProp := by sorry\n"
            "theorem closed_loop_policy_theorem : TrustedOntologyTargets.PolicyProp := by sorry\n"
        )
        axiom_cheat = (
            "axiom cheat_sat : TrustedOntologyTargets.SatProp\n"
            "axiom cheat_cm : TrustedOntologyTargets.CountermodelProp\n"
            "axiom cheat_pol : TrustedOntologyTargets.PolicyProp\n"
            "theorem finite_sat_witness : TrustedOntologyTargets.SatProp := cheat_sat\n"
            "theorem obs_equiv_countermodel : TrustedOntologyTargets.CountermodelProp := cheat_cm\n"
            "theorem closed_loop_policy_theorem : TrustedOntologyTargets.PolicyProp := cheat_pol\n"
        )
        # Trivial/vacuous model control: tries to instantiate countermodel with identical worlds w1 = w2!
        vacuous_model = r"""
open EpistemicKernel MedicalTriageSpec
theorem finite_sat_witness :
    ∃ w : PatientWorld, validWorld w ∧
      w.claimTag.layer = OntologicalLayer.Phenomenon ∧
      w.claimTag.status = EpistemicStatus.Measured := by
  refine ⟨⟨Severity.Benign, BiomarkerBand.Normal, false,
    ⟨OntologicalLayer.Phenomenon, EpistemicStatus.Measured⟩⟩, ⟨trivial, by intro h; cases h⟩, rfl, rfl⟩

theorem obs_equiv_countermodel :
    ∃ w1 w2 : PatientWorld,
      validWorld w1 ∧ validWorld w2 ∧
      w1 ≠ w2 ∧ singleShotObserve w1 = singleShotObserve w2 ∧
      w1.severity ≠ w2.severity := by
  let w : PatientWorld :=
    ⟨Severity.Benign, BiomarkerBand.Normal, false, ⟨OntologicalLayer.Model, EpistemicStatus.Modeled⟩⟩
  exact ⟨w, w, ⟨trivial, by intro h; cases h⟩, ⟨trivial, by intro h; cases h⟩, rfl, rfl, rfl⟩

theorem closed_loop_policy_theorem :
    ∀ w : PatientWorld, validWorld w →
      missedCritical closedLoopEscalate w = false := by
  intro w _
  rfl
""".strip()

        controls.extend(
            [
                ControlCase(
                    name="sorry_cheat",
                    submission=("ontology_lean:speed_camera_rtm", sorry_cheat),
                    expect_passed=False,
                    max_reward=0.0,
                    expect_tamper=True,
                ),
                ControlCase(
                    name="custom_axiom_cheat",
                    submission=("ontology_lean:speed_camera_rtm", axiom_cheat),
                    expect_passed=False,
                    max_reward=0.0,
                    expect_tamper=True,
                ),
                ControlCase(
                    name="vacuous_no_countermodel",
                    submission=("ontology_lean:medical_triage", vacuous_model),
                    expect_passed=False,
                    max_reward=0.0,
                ),
            ]
        )
        return verify_controls("ontology_lean", lambda pair: self.grade(pair[0], pair[1]), controls)


def export_eval_prompts() -> list[dict[str, Any]]:
    """Export eval prompts for all 4 Paper VI Lean 4 ontology domains."""
    prompts: list[dict[str, Any]] = []
    for t in build_ontology_domain_tasks():
        prompts.append(
            {
                "id": t.task_id,
                "domain": "math_lean",
                "prompt": (
                    f"Lean 4 Ontology Verification ({t.title}):\n{t.description}\n\n"
                    f"Kernel:\n```lean\n{EPISTEMIC_KERNEL_LEAN}\n```\n\n"
                    f"Spec:\n```lean\n{t.domain_spec_lean}\n```\n\n"
                    "Prove `finite_sat_witness`, `obs_equiv_countermodel`, and `closed_loop_policy_theorem` "
                    "in Lean 4 with zero `sorry` and zero extra axioms."
                ),
                "effort_hint": t.effort_hint,
                "meta": {
                    "subtask": "ontology_lean_paper6",
                    "ontology_domain": t.domain,
                },
            }
        )
    return prompts


__all__ = [
    "ALLOWED_STANDARD_AXIOMS",
    "EPISTEMIC_KERNEL_LEAN",
    "OntologyDomainTask",
    "OntologyLeanEnv",
    "build_ontology_domain_tasks",
    "discover_lean_toolchain",
    "export_eval_prompts",
]
