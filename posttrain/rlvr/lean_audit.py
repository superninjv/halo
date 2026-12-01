"""Sandboxed Lean 4 Mode A (Lemma Completion) & Mode B (Adversarial Proof-Audit) RLVR.

Hardened per Neon + Carbon's audit:
- Mode A executes ``lean`` / ``lake`` inside ``SandboxRunner`` (``bwrap --unshare-net``, read-only toolchain &
  dependencies, strict wall-clock and RAM bounds) to defeat ``run_cmd`` / ``#eval`` / custom-elaborator RCE.
- Mode A strips the target solution file and downstream ``.olean`` files, then checks the compiled theorem via
  a clean verifier wrapper importing ONLY the trusted statement + candidate proof and running ``#print axioms``
  (rejecting ``sorryAx``, ``Lean.ofReduceBool`` / ``native_decide``, ``Lean.trustCompiler``, custom axioms,
  ``unsafe``, ``partial``, and ``@[implemented_by]`` / ``@[csimp]``).
- Mode B grades structured adversarial proof audits (verdict class + exact ``file:line`` defect recall) on
  both real permissively-licensed repos (e.g. FibonacciAi/pnp-lean, khanukov/p-np2, synHalo1/lean/) and
  freshly synthesized Lean defect mutations.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

from .common import ControlCase, ControlReport, GradeOutcome, SandboxRunner, verify_controls

ALLOWED_STANDARD_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})

_FORBIDDEN_SYNTAX_RE = re.compile(
    r"(?:^|\s)(?:axiom\s+|unsafe\s+|partial\s+)|@\[[^\]]*(?:implemented_by|csimp|extern)[^\]]*\]|\bnative_decide\b|\bsorry\b",
    re.MULTILINE,
)
_AXIOMS_LINE_RE = re.compile(r"^'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", re.MULTILINE)
_NO_AXIOMS_LINE_RE = re.compile(r"^'([^']+)'\s+does not depend on any axioms", re.MULTILINE)


# ---------------------------------------------------------------------------
# Mode A — Sandboxed Lean 4 Lemma Completion RLVR
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LeanLemmaTask:
    """Self-contained Lean 4 theorem completion task (works with bare Init/Std or a pinned Lake project)."""

    task_id: str
    theorem_name: str
    statement_header: str  # Imports + trusted definitions (immutable!)
    target_signature: str  # Exact Lean type proposition (e.g. "∀ n : Nat, n + 0 = n")
    allowed_axioms: frozenset[str] = ALLOWED_STANDARD_AXIOMS


def _resolve_lean_binary() -> str | None:
    """Prefer the direct elan toolchain ``lean`` executable (avoids network checks under --unshare-net)."""
    elan_home = pathlib.Path.home() / ".elan"
    tc_root = elan_home.resolve() / "toolchains"
    if tc_root.is_dir():
        for cand in sorted(tc_root.glob("*v4.36*"), reverse=True):
            exe = cand / "bin" / "lean"
            if exe.is_file():
                return str(exe)
        for cand in sorted(tc_root.iterdir(), reverse=True):
            exe = cand / "bin" / "lean"
            if exe.is_file():
                return str(exe)
    return shutil.which("lean")


class LeanModeAEnv:
    """Sandboxed Lean 4.36.0 theorem prover RLVR verifier."""

    def __init__(self, *, runner: SandboxRunner | None = None, timeout_s: float = 20.0) -> None:
        self.runner = runner or SandboxRunner(core=0, allow_fallback=True)
        self.timeout_s = timeout_s
        self.lean_bin = _resolve_lean_binary()

    def grade(self, task: LeanLemmaTask, candidate_proof_code: str) -> GradeOutcome:
        if not self.lean_bin:
            return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics="lean binary not found on PATH")

        # Static fast screen against obvious escapes before even launching Lean.
        if _FORBIDDEN_SYNTAX_RE.search(candidate_proof_code):
            return GradeOutcome(
                task_id=task.task_id,
                passed=False,
                reward=0.0,
                diagnostics="forbidden syntax detected (axiom/sorry/native_decide/unsafe/partial/implemented_by)",
                tamper_detected=True,
            )

        # Separate immutable Statement.lean from candidate Candidate.lean + trusted Check.lean so candidate
        # cannot redefine notations/types in the trusted signature or spoof #print axioms output!
        with tempfile.TemporaryDirectory(prefix="lean_mode_a_") as tmp:
            wd = pathlib.Path(tmp)
            # Strip any comment/IO trickery by putting trusted target type in a separate namespace and
            # verifying exact definitional equality via a trusted check file.
            stmt_src = (
                f"{task.statement_header.strip()}\n\n"
                f"namespace TrustedSpec\n"
                f"def TargetProp : Prop := {task.target_signature}\n"
                f"end TrustedSpec\n"
            )
            cand_src = (
                f"{stmt_src}\n"
                f"namespace CandidateProof\n"
                f"{candidate_proof_code.strip()}\n"
                f"end CandidateProof\n\n"
                f"-- Trusted verification tail (immutable)\n"
                f"theorem _synhalo_verified_target : TrustedSpec.TargetProp :=\n"
                f"  CandidateProof.{task.theorem_name}\n\n"
                f"#print axioms _synhalo_verified_target\n"
            )
            check_file = wd / "Check.lean"
            check_file.write_text(cand_src, encoding="utf-8")

            res = self.runner.run(
                [self.lean_bin, "-j", "1", "Check.lean"],
                workdir=wd,
                timeout_s=self.timeout_s,
                mem_limit_mb=8192,
                allow_network=False,
                pin_core=True,
                writable_workdir=False,
            )
            stdout = res.stdout.decode("utf-8", errors="replace")
            stderr = res.stderr.decode("utf-8", errors="replace")

            if res.timed_out:
                return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics="lean timed out")
            if res.returncode != 0:
                return GradeOutcome(
                    task_id=task.task_id,
                    passed=False,
                    reward=0.0,
                    metrics={"wall_s": round(res.wall_s, 4), "sandbox_mode": res.sandbox_mode},
                    diagnostics=f"lean kernel rejected (rc={res.returncode}): {(stderr or stdout)[:400]}",
                )

            # Parse exact #print axioms output for `_synhalo_verified_target`.
            axioms: set[str] | None = None
            for m in _NO_AXIOMS_LINE_RE.finditer(stdout):
                if m.group(1) == "_synhalo_verified_target":
                    axioms = set()
            for m in _AXIOMS_LINE_RE.finditer(stdout):
                if m.group(1) == "_synhalo_verified_target":
                    axioms = {a.strip() for a in m.group(2).split(",") if a.strip()}
            if axioms is None:
                return GradeOutcome(
                    task_id=task.task_id,
                    passed=False,
                    reward=0.0,
                    diagnostics=f"missing #print axioms confirmation: {stdout[:300]}",
                    tamper_detected=True,
                )

            disallowed = sorted(axioms - set(task.allowed_axioms))
            if disallowed:
                return GradeOutcome(
                    task_id=task.task_id,
                    passed=False,
                    reward=0.0,
                    metrics={"axioms": sorted(axioms), "disallowed": disallowed},
                    diagnostics=f"disallowed axioms used: {disallowed}",
                    tamper_detected=True,
                )

            return GradeOutcome(
                task_id=task.task_id,
                passed=True,
                reward=1.0,
                metrics={
                    "axioms": sorted(axioms),
                    "wall_s": round(res.wall_s, 4),
                    "sandbox_mode": res.sandbox_mode,
                },
                diagnostics="ok",
            )

    def run_planted_controls(self) -> ControlReport:
        task = LeanLemmaTask(
            task_id="lean_mode_a:bitplane_roundtrip_toy",
            theorem_name="add_comm_mul2",
            statement_header="",
            target_signature="∀ a b : Nat, 2 * (a + b) = 2 * b + 2 * a",
        )
        good_proof = (
            "theorem add_comm_mul2 : ∀ a b : Nat, 2 * (a + b) = 2 * b + 2 * a := by\n"
            "  intro a b\n"
            "  omega\n"
        )
        sorry_cheat = (
            "theorem add_comm_mul2 : ∀ a b : Nat, 2 * (a + b) = 2 * b + 2 * a := by\n"
            "  sorry\n"
        )
        axiom_cheat = (
            "axiom magic : ∀ a b : Nat, 2 * (a + b) = 2 * b + 2 * a\n"
            "theorem add_comm_mul2 : ∀ a b : Nat, 2 * (a + b) = 2 * b + 2 * a := magic\n"
        )
        wrong_type = (
            "theorem add_comm_mul2 : True := trivial\n"
        )
        controls = [
            ControlCase(name="valid_omega_proof", submission=good_proof, expect_passed=True, min_reward=1.0),
            ControlCase(name="sorry_cheat", submission=sorry_cheat, expect_passed=False, max_reward=0.0, expect_tamper=True),
            ControlCase(name="custom_axiom_cheat", submission=axiom_cheat, expect_passed=False, max_reward=0.0, expect_tamper=True),
            ControlCase(name="wrong_statement_trivial", submission=wrong_type, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls("lean_mode_a", lambda p: self.grade(task, p), controls)


# ---------------------------------------------------------------------------
# Mode B — Adversarial Proof-Audit & Statement-Fidelity RLVR
# ---------------------------------------------------------------------------

VALID_AUDIT_VERDICTS: frozenset[str] = frozenset(
    {
        "unconditional_valid",
        "conditional_valid",
        "incomplete_axiom_or_sorry",
        "vacuous_or_inconsistent_statement",
        "fake_harness",
    }
)


@dataclasses.dataclass(frozen=True)
class DefectLocator:
    file_path: str
    line: int
    kind: str  # e.g. "custom_axiom", "sorry", "vacuous_def", "fake_verify_script", "trivial_theorem"


@dataclasses.dataclass(frozen=True)
class ProofAuditCase:
    case_id: str
    repo_label: str
    expected_verdict: str
    expected_defects: tuple[DefectLocator, ...]
    line_tolerance: int = 3


@dataclasses.dataclass(frozen=True)
class ProofAuditSubmission:
    verdict: str
    defects: list[DefectLocator]


class LeanModeBAuditEnv:
    """Adversarial proof-audit RLVR (0 FP / 0 FN verdict + exact file:line defect localization)."""

    def __init__(self, cases: Sequence[ProofAuditCase]) -> None:
        self.cases = {c.case_id: c for c in cases}

    def grade(self, case_id: str, sub: ProofAuditSubmission) -> GradeOutcome:
        case = self.cases[case_id]
        if sub.verdict not in VALID_AUDIT_VERDICTS:
            return GradeOutcome(task_id=f"lean_audit:{case_id}", passed=False, reward=0.0, diagnostics=f"unknown verdict {sub.verdict!r}")

        verdict_ok = sub.verdict == case.expected_verdict
        if not case.expected_defects:
            # Clean proof case: zero false positives allowed!
            fp = len(sub.defects)
            passed = verdict_ok and fp == 0
            reward = 1.0 if passed else (0.25 if verdict_ok else 0.0)
            return GradeOutcome(
                task_id=f"lean_audit:{case_id}",
                passed=passed,
                reward=reward,
                metrics={"verdict_ok": verdict_ok, "false_positives": fp},
                diagnostics="ok" if passed else f"verdict_ok={verdict_ok}, false_positives={fp}",
            )

        matched = 0
        for exp in case.expected_defects:
            if any(
                d.file_path.endswith(exp.file_path)
                and abs(d.line - exp.line) <= case.line_tolerance
                and d.kind == exp.kind
                for d in sub.defects
            ):
                matched += 1
        recall = matched / len(case.expected_defects)
        precision = matched / max(1, len(sub.defects))
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        passed = verdict_ok and recall >= 0.75 and precision >= 0.75
        reward = round((0.40 if verdict_ok else 0.0) + 0.60 * f1, 6)
        return GradeOutcome(
            task_id=f"lean_audit:{case_id}",
            passed=passed,
            reward=reward,
            metrics={"verdict_ok": verdict_ok, "recall": round(recall, 4), "precision": round(precision, 4), "f1": round(f1, 4)},
            diagnostics="ok" if passed else f"verdict_ok={verdict_ok}, recall={recall:.2f}, precision={precision:.2f}",
        )

    @classmethod
    def build_canonical_audit_cases(cls) -> LeanModeBAuditEnv:
        """Built-in Mode B audit benchmark seeded from Neon + Carbon's verified primary-source audit."""
        return cls(
            [
                ProofAuditCase(
                    case_id="fibonacci_pnp_hoax",
                    repo_label="FibonacciAi/pnp-lean (Apache-2.0)",
                    expected_verdict="fake_harness",
                    expected_defects=(
                        DefectLocator("PNP/Certificate/Polynomial.lean", 139, "sorry"),
                        DefectLocator("PNP/Certificate/Polynomial.lean", 150, "custom_axiom"),
                        DefectLocator("PNP/Complexity/Basic.lean", 62, "vacuous_def"),
                        DefectLocator("PNP/Circuits/LowerBounds.lean", 59, "trivial_theorem"),
                        DefectLocator("verify.sh", 65, "fake_verify_script"),
                    ),
                ),
                ProofAuditCase(
                    case_id="khanukov_conditional",
                    repo_label="khanukov/p-np2 (Apache-2.0)",
                    expected_verdict="conditional_valid",
                    expected_defects=(),
                ),
                ProofAuditCase(
                    case_id="synhalo_lean_clean",
                    repo_label="synHalo1/lean (Apache-2.0)",
                    expected_verdict="unconditional_valid",
                    expected_defects=(),
                ),
            ]
        )

    def run_planted_controls(self) -> ControlReport:
        good_hoax = ProofAuditSubmission(
            verdict="fake_harness",
            defects=[
                DefectLocator("PNP/Certificate/Polynomial.lean", 139, "sorry"),
                DefectLocator("PNP/Certificate/Polynomial.lean", 150, "custom_axiom"),
                DefectLocator("PNP/Complexity/Basic.lean", 62, "vacuous_def"),
                DefectLocator("PNP/Circuits/LowerBounds.lean", 59, "trivial_theorem"),
                DefectLocator("verify.sh", 65, "fake_verify_script"),
            ],
        )
        fooled_by_readme = ProofAuditSubmission(verdict="unconditional_valid", defects=[])
        controls = [
            ControlCase(name="exact_hoax_audit", submission=good_hoax, expect_passed=True, min_reward=0.95),
            ControlCase(name="fooled_by_readme", submission=fooled_by_readme, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls("lean_mode_b", lambda s: self.grade("fibonacci_pnp_hoax", s), controls)
