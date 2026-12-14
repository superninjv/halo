#!/usr/bin/env python3
"""Build 100%-public, zero-overlap multi-chapter long-context (`256K` / `512K` / `1M`)
trace generation queues from concise (`<= 8K` token) verified public seed prompts.

Core invariant:
  - Long context comes from genuine multi-chapter, multi-turn deep-reasoning model traces
    (`>85-96%` assistant tokens at native `temperature=1.0, top_p=1.0, reasoning_effort="xhigh"`),
    NEVER from stuffing hundreds of thousands of tokens into a user prompt.
  - Each trajectory stays strictly within ONE verified capability pillar and chains `C`
    disjoint concise public seed problems (`C = 5` for `256K`, `9` for `512K`, `15` for `1M`),
    with `7` substantive multi-part deepening + cross-chapter synthesis follow-ups per chapter
    (`max_turns = 8 * C`: `40`, `72`, `120`). Zero seed reuse across any chapter or session.
  - Every seed prompt is verified `<= 8,000` tokens against the SHA-256-pinned
    `Inkling-2-Mini` tokenizer + `chat_template.jinja`. Every chapter-opening and deepening
    follow-up turn is pre-encoded into bit-exact wire token IDs `[200000, 200004, ..., 200010]`
    verified against `chat_template.jinja` for 100% vLLM KV prefix-cache reuse.
  - Balanced grouping by exact seed token length within each pillar keeps total session user tokens
    `<= 14%` of `target_tokens` (`>=86%` assistant tokens structurally guaranteed at target).
  - Every Turn 0 prompt, every follow-up wire turn, and the Turn 0 + Turn 1 boundary is stride-1
    32-gram decontaminated against pinned `public_long1_v3` (84 held/probe docs) and screened
    for secrets on decoded strings AND serialized rows before atomic `dir_fd` publication.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

POSTTRAIN_DIR = Path(__file__).resolve().parent
TRELLIS_DIR = POSTTRAIN_DIR / "trellis"
for _p in (str(POSTTRAIN_DIR), str(TRELLIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_darkbloom_recovery_queues import _atomic_write_bytes_dirfd, _reject_json_constant  # noqa: E402
from build_hf_ionet_proven_queue import (  # noqa: E402
    CONTENT_TEXT_TOKEN_ID,
    END_MESSAGE_TOKEN_ID,
    MESSAGE_USER_TOKEN_ID,
    _load_verified_v3_and_renderer,
    _norm_prompt_sha,
)
from build_hf_ionet_varied_queue import _row_has_secret  # noqa: E402
from build_openrouter_wave2_queues import (  # noqa: E402
    DEFAULT_HELD_DIR,
    DEFAULT_MODEL_DIR,
    _assert_no_symlinks,
)
from pack_openrouter_traces import (  # noqa: E402
    _paths_overlap_either_direction,
    _read_regular_file_bytes,
)

os.umask(0o077)

HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
ALLOWED_EFFORTS = frozenset({"xhigh", "max"})
MAX_SEED_PROMPT_TOKENS = 8_000
MAX_FOLLOWUP_TOKENS = 8_000
TURNS_PER_CHAPTER = 8  # 1 chapter-open problem + 6 distinct pillar facets + 1 cross-chapter audit
MAX_SESSION_USER_FRACTION = 0.14  # Total user tokens across all chapters <= 14% of target_tokens

# Multi-chapter band specs: NEVER artificially cap per-turn `max_tokens`; `target_tokens`
# controls when the driver stops queueing additional turns.
BAND_SPECS: dict[str, dict[str, int]] = {
    "long_256k": {
        "chapters_per_session": 5,
        "max_turns": 40,  # 5 chapters x 8 turns
        "target_tokens": 190_000,
        "min_turns": 2,
        "min_keep_tokens": 131_072,
    },
    "long_512k": {
        "chapters_per_session": 9,
        "max_turns": 72,  # 9 chapters x 8 turns
        "target_tokens": 390_000,
        "min_turns": 2,
        "min_keep_tokens": 262_144,
    },
    "long_1m": {
        "chapters_per_session": 15,
        "max_turns": 120,  # 15 chapters x 8 turns
        "target_tokens": 740_000,
        "min_turns": 2,
        "min_keep_tokens": 524_288,
    },
}

# Target band weights (by total seeds allocated) across bands when building from a seed pool.
DEFAULT_BAND_SEED_SHARES: dict[str, float] = {
    "long_256k": 0.50,
    "long_512k": 0.28,
    "long_1m": 0.22,
}

DOMAIN_TO_PILLAR: dict[str, str] = {
    "systems": "systems_code_engineering",
    "ml_kernels": "systems_code_engineering",
    "systems_code": "systems_code_engineering",
    "systems_code_engineering": "systems_code_engineering",
    "competitive_coding": "code_algorithms_python",
    "algorithms_python": "code_algorithms_python",
    "code_algorithms_python": "code_algorithms_python",
    "olympiad_math": "olympiad_math_proofs",
    "phd_math": "olympiad_math_proofs",
    "olympiad_math_proofs": "olympiad_math_proofs",
    "hard_stem": "hard_stem_sciences",
    "hard_stem_sciences": "hard_stem_sciences",
    "stem_physics": "hard_stem_sciences",
    "stem_chemistry": "hard_stem_sciences",
    "stem_biology": "hard_stem_sciences",
    "stem_computer_science": "hard_stem_sciences",
    "stem_economics": "hard_stem_sciences",
    "stem_engineering": "hard_stem_sciences",
    "scientific_papers": "scientific_papers_arxiv",
    "arxiv_papers": "scientific_papers_arxiv",
    "scientific_papers_arxiv": "scientific_papers_arxiv",
    "formal_verification": "formal_lean4_proofs",
    "formal_lean4": "formal_lean4_proofs",
    "formal_lean4_proofs": "formal_lean4_proofs",
    "defensive_security": "protocols_rfcs_security",
    "protocols_security": "protocols_rfcs_security",
    "protocols_rfcs_security": "protocols_rfcs_security",
    "book_discussion": "book_discussion_classics",
    "book_discussion_classics": "book_discussion_classics",
}

EXHAUSTIVE_MANDATE = (
    "Work through every step from first principles without skipping algebra, code, proofs, or edge cases. "
    "Deliver a complete, self-contained technical artifact (full derivations/proofs, concrete worked examples "
    "or runnable code, explicit failure modes, and exact citations to prior chapters/turns) — never abbreviate."
)

# 15 distinct deepening facets per pillar (grouped in 3-step triplets across chapters,
# rotating cleanly with zero repetition across up to 15 chapters).
PILLAR_DEEPENING_FACETS: dict[str, list[str]] = {
    "systems_code_engineering": [
        "Conduct an adversarial concurrency and memory-ordering audit of {chap_ref}: enumerate every data race, ABA hazard, lock-inversion cycle, and weak-memory reordering bug under C++11/Rust atomics, and supply exact corrected synchronization code.",
        "Build a complete crash-consistency and durability failure matrix for {chap_ref}: analyze power loss, torn writes, fsync reordering, partial flushes, and SIGKILL recovery, specifying exact WAL/state-machine replay invariants.",
        "Design a lock-free or wait-free alternative to the hottest critical path in {chap_ref}, including safe memory reclamation (hazard pointers vs epoch-based reclamation), formal progress guarantees, and ABA-proof tagging.",
        "Write a formal TLA+-style state-machine specification capturing safety and liveness invariants for {chap_ref}, then construct the shortest counterexample trace when any single invariant is weakened.",
        "Perform a microarchitectural and cache-hierarchy analysis of {chap_ref}: diagnose false sharing, TLB thrashing, branch misprediction, and NUMA stalls, and write concrete AoS-to-SoA / cache-aligned data-layout code.",
        "Design a deterministic fault-injection and property-based fuzzing harness for {chap_ref}: specify the schedule-exploration strategy, crash points, shrinking rules, and invariant oracle code.",
        "Model tail latency (p99/p99.9/p99.99) and overload back-pressure for {chap_ref}: derive queueing dynamics, head-of-line blocking thresholds, and concrete admission-control algorithms.",
        "Design a zero-downtime rolling-upgrade and storage/wire ABI evolution protocol for {chap_ref}: handle mixed-version clusters, forward/backward compatibility, feature fencing, and safe rollback.",
        "Perform an adversarial security and resource-exhaustion audit of {chap_ref}: cover algorithmic-complexity DoS, memory amplification, FD/inode exhaustion, symlink/TOCTOU races, and exact fail-closed bounds.",
        "Formulate a quantitative roofline performance model (bandwidth vs compute, syscall amortization, batching curves) predicting throughput and latency of {chap_ref} across 1, 8, 64, and 256 cores.",
        "Design a clean, minimal, hardened reference implementation of the core subsystem in {chap_ref} integrating concurrency safety, crash recovery, and bounded memory with inline invariant proofs.",
        "Construct a multi-node distributed extension of {chap_ref}: handle network partitions, split-brain fencing epochs, clock skew, quorum reconfiguration, and linearizable vs causal reads.",
        "Audit {chap_ref} under silent hardware corruption and Byzantine bit flips (RAM/disk/network): specify end-to-end checksums, Merkle verification, scrubbing cadence, and quarantine protocols.",
        "Compare three fundamentally different architectural philosophies for solving {chap_ref} (thread-per-core shared-nothing vs work-stealing shared-memory vs actor message-passing), quantifying memory and latency.",
        "Analyze kernel-interface portability across Linux (io_uring/epoll/futex), BSD/macOS (kqueue), differing page sizes (4 KiB vs 64 KiB), and endianness for {chap_ref}, fixing every non-portable assumption.",
    ],
    "code_algorithms_python": [
        "Give a rigorous proof of correctness (loop invariants, termination, inductive step) and a tight asymptotic lower bound (information-theoretic or fine-grained reduction) for {chap_ref}.",
        "Construct an adversarial worst-case input generator and brute-force differential stress-test suite in Python targeting every degenerate boundary condition of {chap_ref}.",
        "Solve {chap_ref} using a completely different algorithmic paradigm (e.g., divide-and-conquer, offline CDQ, convex-hull trick, network flow, generating functions, or word-RAM bitsets), proving correctness and constant-factor trade-offs.",
        "Design a dynamic/online variant of {chap_ref} with interleaved updates and queries: specify the exact data structure, implementation, and potential-function amortized complexity proof.",
        "Port the optimal algorithm for {chap_ref} to allocation-free cache-aware C++20 or Rust with explicit integer-overflow guards, flat arrays, and SIMD vectorization analysis.",
        "Generalize {chap_ref} along two harder axes (weighted/multi-dimensional, k-th optimal, arbitrary composite modulus, or uniform sampling of optimal solutions) and derive the exact recurrence and code.",
        "Design a randomized or approximation algorithm for the generalized variant of {chap_ref}: prove sharp concentration bounds via Chernoff/Hoeffding/martingales and derandomize one core step.",
        "Design an external-memory (I/O-model) or sublinear-space streaming algorithm for {chap_ref} when N exceeds RAM by 100x, deriving exact I/O and pass bounds in terms of B and M.",
        "Design a work-efficient parallel PRAM / fork-join algorithm for {chap_ref}, deriving both total Work W(n) and critical-path Span D(n) and addressing skewed inputs.",
        "Analyze parameterized complexity (FPT) and kernelization for a hard generalized variant of {chap_ref}, giving either an explicit FPT algorithm or a W[1]-hardness reduction.",
        "Formulate {chap_ref} as an ILP/LP/SDP, derive its exact dual, prove complementary slackness conditions, and bound the integrality gap with an explicit tight instance.",
        "Design a fully persistent (immutable, version-branching) data structure for {chap_ref} supporting O(log N) historical queries with exact node-copying space analysis and runnable code.",
        "Explore a two-player adversarial or online-competitive game variant of {chap_ref} (Sprague-Grundy nimbers, minimax retrograde analysis, or competitive ratio against an adaptive adversary).",
        "Prove a tight space-time trade-off or communication-complexity lower bound (via fooling sets or indexing reduction) for distributed/streaming {chap_ref}.",
        "Construct a linear-time certifying algorithm for {chap_ref} that outputs both the optimal solution and a compact, independently O(N)-verifiable certificate of optimality/infeasibility.",
    ],
    "olympiad_math_proofs": [
        "Construct a completely independent second proof of the main result in {chap_ref} using a fundamentally different mathematical framework (algebraic vs combinatorial, geometric vs analytic, probabilistic, or spectral).",
        "Characterize EVERY equality case, extremal configuration, or boundary condition where the bound/claim in {chap_ref} is tight, proving both necessity and sufficiency explicitly.",
        "Stress-test every hypothesis in {chap_ref}: drop each hypothesis one at a time and either construct an explicit minimal counterexample or prove that the hypothesis was redundant.",
        "Formulate the strongest natural higher-dimensional, multi-variable, or non-commutative generalization of {chap_ref}; either prove it completely or establish the exact failure threshold via explicit counterexample.",
        "Derive sharp asymptotic behavior for {chap_ref} as the primary parameter tends to infinity or zero: extract both leading term, second-order correction, optimal constant, and rigorous error bounds.",
        "Reformulate {chap_ref} in a dual or transform space (Fourier/Mellin, generating functions, Legendre/Fenchel duality, projective duality, or representation theory) and prove a new structural corollary.",
        "Extract an explicit constructive algorithm from every existential step in {chap_ref} (or prove a topological/complexity obstruction) and analyze exact arithmetic/bit complexity.",
        "Connect {chap_ref} formally to a landmark theorem (Szemeredi, Turan, Brunn-Minkowski, Chevalley-Warning, Spectral Graph Theory, or Number Fields) and prove an explicit reduction.",
        "Investigate a discrete-to-continuous, finite-field, or p-adic analogue of {chap_ref}, rigorously proving which phenomena survive and which acquire genuine obstructions.",
        "Prove a quantitative stability (robustness) theorem for the extremal family of {chap_ref}: if an instance is within epsilon of optimal, bound its explicit distance to the extremal family.",
        "Analyze the probabilistic/typical random-instance analogue of {chap_ref} (concentration, sharp threshold, limiting distribution) contrasted sharply with the worst-case extremal bound.",
        "Construct an explicit family of near-extremal decoy configurations that defeat naive greedy/inductive attacks on {chap_ref}, quantifying how closely they approach the sharp bound.",
        "Develop the generating-function or recurrence characterization of the counting version of {chap_ref}, locating dominant singularities and deriving saddle-point/transfer asymptotics.",
        "Compute the full automorphism/symmetry group acting on the solution space of {chap_ref} and use representation theory or invariant polynomials to factor the core operator.",
        "Prove a sharp converse/inverse theorem for {chap_ref}: given only the conclusion (or a mild strengthening), deduce the exact structural properties forced on the input object.",
    ],
    "hard_stem_sciences": [
        "Perform a full dimensional analysis, scaling-law derivation, and limiting-regime verification (zero, infinite, classical, continuum, thermodynamic limits) of every equation in {chap_ref}.",
        "Extend the derivation in {chap_ref} beyond leading order: compute the next-order perturbation/nonlinear correction explicitly, determine its exact radius of validity, and identify secular breakdowns.",
        "Relax the two strongest idealized assumptions hidden in {chap_ref} (homogeneity, equilibrium, Markovianity, ideal-medium, complete markets) and derive exact quantitative shifts in observables.",
        "Design a decisive experimental/observational falsification protocol distinguishing {chap_ref} from its closest competing theory: specify sample sizes, power, controls, error budgets, and null signatures.",
        "Develop a high-order numerical discretization solver for the governing equations of {chap_ref}: prove consistency, stability (CFL/von Neumann/stiffness), conservation laws, and write clean solver code.",
        "Introduce stochastic noise, thermal/finite-size fluctuations, or quenched disorder into {chap_ref} (Langevin/Fokker-Planck/master equation) and derive exact fluctuation-dissipation and escape-rate formulas.",
        "Formulate the inverse problem for {chap_ref}: given noisy sparse measurements, derive parameter identifiability, Fisher information / Cramér-Rao bounds, conditioning, and optimal regularization.",
        "Couple {chap_ref} across scales (micro-to-macro coarse-graining, renormalization group, or multi-physics feedback) and derive the effective macroscopic transport/response coefficients.",
        "Perform linear stability analysis and derive weakly nonlinear amplitude equations to classify every instability, bifurcation, and tipping-point threshold in {chap_ref}.",
        "Derive an exact variational principle (action functional, free-energy, maximum entropy, or HJB equation) whose Euler-Lagrange equations recover {chap_ref}, plus all Noether conservation laws.",
        "Perform a global sensitivity and uncertainty-quantification analysis (Sobol indices, adjoint sensitivities, interval bounds) ranking which parameters dominate predictive variance in {chap_ref}.",
        "Analyze an extreme boundary regime (strong coupling, far-from-equilibrium, relativistic/quantum, or bottlenecked capacity) where the constitutive laws of {chap_ref} break down, and derive the replacement micro-model.",
        "Analyze measurement back-action, instrument transfer functions, aliasing, and deconvolution bias on real-world observations of {chap_ref}, deriving an unbiased estimator.",
        "Derive fundamental theoretical limits (Carnot/Landauer/Shannon/Cramér-Rao/thermodynamic bounds) constraining any physically realizable implementation of {chap_ref}.",
        "Formulate an optimal control / intervention problem on the extended dynamics of {chap_ref}: derive Pontryagin optimality conditions, feedback robustness, and failure modes under misspecification.",
    ],
    "scientific_papers_arxiv": [
        "Reconstruct in complete, self-contained mathematical detail every skipped derivation, proof step, and hidden regularity hypothesis omitted in {chap_ref}.",
        "Mount an adversarial referee critique of {chap_ref}: identify the three sharpest hidden assumptions, confounders, or failure regimes, and construct an explicit mathematical counterexample for at least one.",
        "Design a decisive ablation, negative-control, and compute-matched experimental falsification matrix for {chap_ref}, specifying exact baselines, statistical power tests, and decision criteria.",
        "Generalize the main theorem/method in {chap_ref} by relaxing its strongest assumption (IID -> mixing/martingale, Gaussian -> heavy-tailed, convex -> non-convex, clean -> adversarial corruption) and derive the new rate.",
        "Perform an exact compute, memory, and communication scaling analysis deploying {chap_ref} at 100x scale, identifying the true asymptotic bottleneck and designing a bounded-error acceleration.",
        "Propose a contrasting alternative estimator/architecture attacking the exact scientific problem of {chap_ref} via an orthogonal principle; prove its guarantees and characterize exact crossover regimes.",
        "Audit reproducibility, hyperparameter fragility, conditioning, and numerical stability of {chap_ref}: pinpoint every undocumented detail capable of flipping empirical conclusions.",
        "Derive an information-theoretic minimax lower bound (via Le Cam, Fano, or Assouad's method) for the core estimation/inference problem in {chap_ref} and quantify the exact gap to the upper bound.",
        "Analyze distribution shift, model misspecification, and out-of-domain breakdown of {chap_ref}, proving explicit robustness bounds or constructing a worst-case shift failure.",
        "Design a minimal synthetic benchmark with exact analytical ground truth exposing the phase transition where {chap_ref} transitions from success to failure, including full reference simulation code.",
        "Connect {chap_ref} formally to two adjacent research subfields via an exact reduction/equivalence and import a sharper theorem from one subfield to tighten {chap_ref}'s bound.",
        "Write an exact, implementation-ready algorithmic specification of an improved hardened version of {chap_ref}, handling edge cases, numerical precision, stopping criteria, and invariance checks.",
        "Investigate statistical-vs-computational gaps for {chap_ref}: analyze whether any gap between the minimax bound and polynomial-time algorithms reflects SQ/low-degree hardness.",
        "Critically audit the evaluation metrics of {chap_ref}: expose ways trivial baselines or tuning artifacts can game them, and construct invariant proper-scoring replacement metrics.",
        "Extend {chap_ref} to an online, continual, or decentralized multi-agent setting, deriving the exact new regret, interference, or consensus penalty terms.",
    ],
    "formal_lean4_proofs": [
        "Audit {chap_ref} for every hidden axiom, `sorry`, universe restriction, non-computable dependency, or brittle tactic step, and write a clean, kernel-minimal Lean 4 formalization.",
        "Generalize the core theorem/definition in {chap_ref} in Lean 4 to maximum natural algebraic/order/categorical generality (minimal typeclasses, explicit universes) and supply the full Lean 4 proof.",
        "State and prove in Lean 4 the converse, dual, or sharp obstruction theorem showing why dropping each key hypothesis of {chap_ref} fails via explicit Lean 4 counterexample structures.",
        "Build a constructive / `Decidable` executable counterpart of {chap_ref} in Lean 4 (or formally isolate `Classical.choice`), including soundness and completeness theorems.",
        "Build a Mathlib-grade API around {chap_ref} in Lean 4: prove `@[simp]` normal-form lemmas, monotonicity/functoriality lemmas, congruence lemmas, and `ext`/induction principles.",
        "Supply a second structurally distinct Lean 4 proof of the core theorem in {chap_ref} (term-mode/algebraic vs tactic-mode/inductive) and compare kernel proof-term structure and elaboration cost.",
        "Design a focused Lean 4 `macro`/`tactic` helper or disciplined `simp`/`aesop` lemma set automating the recurring subgoals of {chap_ref}, demonstrating it on concrete goals.",
        "Analyze definitional equality (`rfl`) vs propositional equality (`=`) and typeclass diamond hazards in {chap_ref}, refactoring definitions cleanly to eliminate `rw`/`simp` friction.",
        "Formalize a quantitative finitary/combinatorial bound (`Finset.card`, `Fintype`, `ENat`/`NNReal`) associated with {chap_ref} in Lean 4.",
        "Prove isomorphism/equivalence transport (`Equiv`, `RingEquiv`, or `OrderIso`) invariance for {chap_ref} in Lean 4 and apply it to simplify a concrete non-trivial instance.",
        "Formalize an explicit round-trip bijection between two alternative encodings of the core object in {chap_ref} (inductive vs functional, or bundled `Structure` vs unbundled predicate).",
        "Write an adversarial Lean 4 edge-case verification module testing empty types, subsingletons, zero-characteristic rings, or degenerate bounds against every theorem in {chap_ref}.",
        "Extend {chap_ref} to an arbitrary indexed/dependent family (`Pi`/`Sigma`/colimit) in Lean 4 and prove the corresponding universal property.",
        "Construct a small proof-by-reflection engine (computable AST + denotation + soundness theorem) in Lean 4 for a decidable fragment of {chap_ref}.",
        "Prove explicit well-founded termination (`termination_by`/`decreasing_by`/`Acc`) for recursive functions or structural inductions in {chap_ref}, eliminating all partiality.",
    ],
    "protocols_rfcs_security": [
        "Construct a complete formal state-machine specification (all states, valid transitions, invalid-input fail-closed transitions, timers, and retransmission bounds) for {chap_ref}.",
        "Perform a rigorous Dolev-Yao / active-network-adversary threat analysis of {chap_ref}: analyze downgrade, replay, truncation, reflection, confusion, and oracle attacks with concrete attack transcripts.",
        "Audit cryptographic primitives, key schedule, transcript binding, domain separation, nonce discipline, KCI/UKS resistance, and constant-time/padding side channels relevant to {chap_ref}.",
        "Design a post-quantum hybrid upgrade and cryptographic-agility transition for {chap_ref}: analyze message-size inflation, MTU/PMTUD fragmentation, downgrade defense, and safe deprecation.",
        "Perform an exhaustive wire-format and parser-differential audit of {chap_ref}: construct ambiguous/malformed/nested/overflow payloads that split compliant parsers, and write strict canonical ABNF/grammar rules.",
        "Analyze DoS, amplification, and asymmetric CPU/memory-exhaustion vectors against {chap_ref}: design stateless-cookie/retry, rate-limiting, and strict per-connection memory caps.",
        "Analyze transport interactions (congestion, reordering, NAT rebinding, head-of-line blocking, middlebox ossification) for {chap_ref}, specifying safe probing without downgrade exposure.",
        "Build a ProVerif/Tamarin-style formal symbolic verification model (processes, equational theory, secrecy and injective-agreement queries) for hardened {chap_ref}, noting symbolic blind spots.",
        "Audit PKI, revocation, identity binding, trust-store agility, clock-skew tolerance, and zero-downtime secret rotation lifecycles for {chap_ref}.",
        "Design a grammar-guided differential fuzzer and compliance test suite targeting {chap_ref}: specify seed corpus, structural mutation operators, and security-invariant oracles.",
        "Analyze privacy, metadata leakage, and traffic-analysis surfaces in {chap_ref} (lengths, timing, linkability, error distinguishers) and design concrete constant-time/padding/unlinkability mitigations.",
        "Trace adversarial mixed-version backward-compatibility failure modes when legacy clients, servers, and proxies interact with hardened {chap_ref} endpoints.",
        "Design a zero-copy, memory-safe parser and state-machine engine specification for {chap_ref} with explicit bounds, zero unbounded allocations, and zero secret-logging/oracle leakage.",
        "Analyze multi-party, federation, and proxy/delegation security threats in {chap_ref} (confused-deputy, ambient authority, audience restriction, hop-by-hop vs end-to-end integrity).",
        "Produce a formal RFC 2119/8179 normative compliance checklist (MUST/MUST NOT/SHOULD) for {chap_ref} mapped 1-to-1 to concrete threat vectors and extreme-network operating bounds.",
    ],
    "book_discussion_classics": [
        "Perform a granular close reading of the rhetorical architecture, syntax, figurative patterns, and structural ironies in {chap_ref}, showing how form performs or subverts explicit theme.",
        "Construct a rigorous philosophical/literary counter-argument challenging {chap_ref} from a genuinely opposing critical tradition (formalist vs historicist, stoic vs existentialist, realist vs idealist), steelmanning every point.",
        "Interrogate the historical, legal, economic, and material conditions presupposed or strategically concealed by {chap_ref}: trace silenced voices, institutions, and structural contradictions.",
        "Perform an epistemological and narratological audit of {chap_ref}: dissect narrative reliability, focalization, temporal framing, and exact boundaries between narrator assertion and implied author.",
        "Place {chap_ref} in comparative dialogue with two distinct classical/philosophical works from different eras confronting the same ethical or metaphysical dilemma, tracing exact convergences and fractures.",
        "Isolate the most morally ambiguous or unsettling argument/passage in {chap_ref} and build both the strongest principled defense and the sharpest textual critique.",
        "Analyze structural symmetries, recurring motifs, mirror scenes, and architectural pacing in {chap_ref}, showing how early details prefigure or invert later developments.",
        "Construct an analytical taxonomy of agency, causality, necessity/fate, and moral responsibility in {chap_ref}, testing competing philosophical theories of action against textual evidence.",
        "Trace shifting interpretive paradigms and reception history surrounding {chap_ref}, separating genuine textual undecidability from anachronistic projection.",
        "Analyze the rhetoric of persuasion and implied-reader construction in {chap_ref}: examine which presuppositions the text flatters before destabilizing and where argument yields to myth or satire.",
        "Examine translation, lexical-field, textual-transmission, and genre-convention pressures shaping meaning in {chap_ref}, comparing key structural allusions.",
        "Interrogate the tension between public/political order and private conscience/interiority in {chap_ref}, testing whether it resolves toward synthesis, tragedy, or ironic detachment.",
        "Construct a typology of epistemological methods deployed in {chap_ref} (dialogue, empirical observation, confession, legal disputation, dramatic irony) and evaluate which survive its own tests.",
        "Run a counterfactual structural thought experiment on {chap_ref}: minimally alter two pivotal premises or turning points and trace rigorously what happens to thematic coherence and necessity.",
        "Examine time, memory, nostalgia, and historical decay/progress in {chap_ref}, showing how temporal architecture encodes the author's anthropology or cosmology.",
    ],
}


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _strict_parse_float(s: str) -> float:
    val = float(s)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON float forbidden: {s!r}")
    return val


def _strict_json_loads(raw_text: str) -> Any:
    return json.loads(
        raw_text,
        parse_constant=_reject_json_constant,
        parse_float=_strict_parse_float,
        object_pairs_hook=_reject_dup_keys,
    )


def _render_turn0_ids_strict(fast_tok: Any, jinja_tmpl: Any, user_prompt: str, effort: str) -> list[int]:
    if effort not in ALLOWED_EFFORTS:
        raise ValueError(f"Unsupported reasoning_effort: {effort!r}")
    rendered = jinja_tmpl.render(
        messages=[{"role": "user", "content": user_prompt}],
        add_generation_prompt=False,
        reasoning_effort=effort,
    )
    ids = fast_tok.encode(rendered, add_special_tokens=False).ids
    if not ids:
        raise RuntimeError("Empty Turn 0 prompt tokenization")
    if ids[-1] != END_MESSAGE_TOKEN_ID:
        raise RuntimeError(f"Turn 0 prompt did not end with END_MESSAGE ({END_MESSAGE_TOKEN_ID}): tail={ids[-5:]}")
    return [int(x) for x in ids]


def _encode_and_verify_followup_ids(
    fast_tok: Any,
    jinja_tmpl: Any,
    followup_text: str,
    effort: str,
    *,
    verify_jinja: bool = True,
) -> list[int]:
    """Encode a follow-up user turn as `[200000, 200004] + body_ids + [200010]` and verify
    100% bit-exactness against `chat_template.jinja` in a multi-turn conversation."""
    body_ids = [int(x) for x in fast_tok.encode(followup_text, add_special_tokens=False).ids]
    if not body_ids:
        raise RuntimeError("Empty follow-up tokenization")
    if any(tok_id >= 199998 for tok_id in body_ids):
        raise ValueError(f"Follow-up text produced special token IDs: {[t for t in body_ids if t >= 199998]}")
    wire_ids = [MESSAGE_USER_TOKEN_ID, CONTENT_TEXT_TOKEN_ID, *body_ids, END_MESSAGE_TOKEN_ID]
    if len(wire_ids) > MAX_FOLLOWUP_TOKENS:
        raise ValueError(
            f"Follow-up turn too long ({len(wire_ids)} > {MAX_FOLLOWUP_TOKENS}): {followup_text[:80]!r}"
        )

    if verify_jinja:
        dummy_msgs = [
            {"role": "user", "content": "Initial concise question."},
            {"role": "assistant", "reasoning_content": "Step by step.", "content": "Initial concise answer."},
            {"role": "user", "content": followup_text},
        ]
        full_rendered = jinja_tmpl.render(
            messages=dummy_msgs,
            add_generation_prompt=False,
            reasoning_effort=effort,
        )
        prefix_rendered = jinja_tmpl.render(
            messages=dummy_msgs[:2],
            add_generation_prompt=False,
            reasoning_effort=effort,
        )
        full_ids = [int(x) for x in fast_tok.encode(full_rendered, add_special_tokens=False).ids]
        prefix_ids = [int(x) for x in fast_tok.encode(prefix_rendered, add_special_tokens=False).ids]
        if full_ids[: len(prefix_ids)] != prefix_ids:
            raise RuntimeError("chat_template.jinja prefix instability across multi-turn append!")
        jinja_suffix = full_ids[len(prefix_ids) :]
        if jinja_suffix != wire_ids:
            raise RuntimeError(
                f"Follow-up wire token IDs diverge from chat_template.jinja! "
                f"wire={wire_ids[:10]}..{wire_ids[-5:]} jinja={jinja_suffix[:10]}..{jinja_suffix[-5:]}"
            )
    return wire_ids


def _resolve_pillar(row: dict[str, Any]) -> str:
    dom = str(row.get("domain") or "").strip().lower()
    src = str(row.get("source") or "").strip().lower()
    if dom in DOMAIN_TO_PILLAR:
        return DOMAIN_TO_PILLAR[dom]
    if dom == "systems_spec":
        if src.startswith("spec:python_peps") or "pep" in src:
            return "protocols_rfcs_security"
        if src.startswith("code:"):
            return "systems_code_engineering"
    if dom.startswith("stem_"):
        return "hard_stem_sciences"
    if src.startswith("code:") or "repo" in src:
        return "systems_code_engineering"
    if src.startswith("arxiv"):
        return "scientific_papers_arxiv"
    if src.startswith("gutenberg") or src.startswith("standardebooks"):
        return "book_discussion_classics"
    if src.startswith("ietf_rfc") or src.startswith("nist") or "pep" in src:
        return "protocols_rfcs_security"
    raise ValueError(f"Cannot map seed row id={row.get('id')!r} domain={dom!r} source={src!r} to known pillar")


def _plan_pillar_sessions(
    n_seeds: int,
    shares: dict[str, float],
) -> dict[str, int]:
    """Allocate `n_seeds` of a single pillar into disjoint multi-chapter sessions across
    `long_1m` (15 seeds/session), `long_512k` (9 seeds/session), and `long_256k` (5 seeds/session),
    guaranteeing proportional band representation and zero seed reuse."""
    c_1m = BAND_SPECS["long_1m"]["chapters_per_session"]
    c_512 = BAND_SPECS["long_512k"]["chapters_per_session"]
    c_256 = BAND_SPECS["long_256k"]["chapters_per_session"]

    # Allocate largest bands first so smaller pillars (>= 50 seeds) still get 1M & 512K presence
    n_1m = int(round((n_seeds * shares["long_1m"]) / c_1m))
    if n_1m * c_1m > n_seeds:
        n_1m = n_seeds // c_1m
    rem_after_1m = n_seeds - n_1m * c_1m

    # Ensure if pillar has >= 55 seeds it gets at least 1 1M session and 2 512K sessions
    if n_seeds >= 55 and n_1m == 0:
        n_1m = 1
        rem_after_1m = n_seeds - c_1m

    share_512_rel = shares["long_512k"] / max(1e-9, shares["long_512k"] + shares["long_256k"])
    n_512 = int(round((rem_after_1m * share_512_rel) / c_512))
    while n_512 * c_512 > rem_after_1m:
        n_512 -= 1
    rem_after_512 = rem_after_1m - n_512 * c_512
    n_256 = rem_after_512 // c_256

    # Verify strict disjoint seed budget
    used = n_1m * c_1m + n_512 * c_512 + n_256 * c_256
    assert used <= n_seeds
    return {"long_256k": n_256, "long_512k": n_512, "long_1m": n_1m}


def _format_chapter_opener(chap_num: int, prev_end_turn: int, seed_prompt: str) -> str:
    return (
        f"[Chapter {chap_num} — New Problem & Cross-Session Connection]\n"
        f"Now tackle this fresh problem completely from first principles without abbreviating. "
        f"Provide full derivations, proofs/implementations, and edge-case checks. "
        f"In a dedicated final section, explicitly compare its core mechanisms, assumptions, and "
        f"failure modes against our earlier work across Chapters 1-{chap_num - 1} (Turns 1-{prev_end_turn}):\n\n"
        f"{seed_prompt}"
    )


def _partition_balanced_chapters(
    later_ok: list[dict[str, Any]],
    ch1_only: list[dict[str, Any]],
    session_specs: list[tuple[int, int]],
    t0_len_by_id: dict[str, int],
    rng: random.Random,
) -> list[list[dict[str, Any]]]:
    """Partition disjoint seeds into chapter groups matching `session_specs` (`(chapters, target_tokens)`).
    Seeds whose wrapped Chapter 2+ opener exceeds `MAX_FOLLOWUP_TOKENS` (`ch1_only`) are strictly
    pinned to Chapter 1 (`index 0`, where no opener wrapper is added); remaining slots are balanced
    by exact token length via LPT (`running_toks / target_tokens`) so no session clumps long seeds."""
    n_sess = len(session_specs)
    need_total = sum(c for c, _ in session_specs)
    take_ch1 = min(len(ch1_only), n_sess)
    need_later = need_total - take_ch1
    if need_later > len(later_ok):
        raise ValueError(f"Need {need_later} later-opener-eligible seeds, have {len(later_ok)}")

    groups: list[list[dict[str, Any]]] = [[] for _ in range(n_sess)]
    running_toks: list[int] = [0 for _ in range(n_sess)]
    pinned_ch1: list[bool] = [False for _ in range(n_sess)]

    if take_ch1 > 0:
        # Select shortest ch1_only seeds first, assign longest-first to highest-target sessions
        ch1_dec = [(t0_len_by_id[str(s["id"]).strip()], rng.random(), s) for s in ch1_only]
        ch1_dec.sort(key=lambda x: (x[0], x[1]))
        chosen_ch1 = ch1_dec[:take_ch1]
        chosen_ch1.sort(key=lambda x: (-x[0], x[1]))
        # Prefer sessions with larger target_tokens for large Chapter 1 seeds
        sess_order = sorted(range(n_sess), key=lambda si: (-session_specs[si][1], si))
        for si, (tok_len, _, seed_row) in zip(sess_order, chosen_ch1):
            groups[si].append(seed_row)
            running_toks[si] += tok_len
            pinned_ch1[si] = True

    # Pick shortest `need_later` later_ok seeds, then assign longest-first (LPT) to lowest user-fraction session
    lat_dec = [(t0_len_by_id[str(s["id"]).strip()], rng.random(), s) for s in later_ok]
    lat_dec.sort(key=lambda x: (x[0], x[1]))
    chosen_lat = lat_dec[:need_later]
    chosen_lat.sort(key=lambda x: (-x[0], x[1]))

    for tok_len, _, seed_row in chosen_lat:
        best_si = min(
            (si for si in range(n_sess) if len(groups[si]) < session_specs[si][0]),
            key=lambda si: (
                running_toks[si] / float(session_specs[si][1]),
                len(groups[si]) / float(session_specs[si][0]),
                si,
            ),
        )
        groups[best_si].append(seed_row)
        running_toks[best_si] += tok_len

    for si, (g, (want_c, _)) in enumerate(zip(groups, session_specs)):
        assert len(g) == want_c
        if pinned_ch1[si]:
            tail = g[1:]
            rng.shuffle(tail)
            g[1:] = tail
        else:
            rng.shuffle(g)
    return groups


def _build_multichapter_followups(
    pillar: str,
    chapter_seeds: list[dict[str, Any]],
) -> list[str]:
    """Build exact chronological multi-chapter follow-up prompts (`8 * C - 1` follow-ups for
    `C` chapters): 7 deepening/synthesis turns after Chapter 1, then for each Chapter `c = 2..C`,
    1 chapter-open problem prompt + 7 deepening/cross-chapter-synthesis turns."""
    facets = PILLAR_DEEPENING_FACETS[pillar]
    n_facets = len(facets)
    followups: list[str] = []

    for chap_idx_0, seed_row in enumerate(chapter_seeds):
        chap_num = chap_idx_0 + 1
        chap_start_turn = 1 + chap_idx_0 * TURNS_PER_CHAPTER  # 1-indexed global turn of chapter open

        if chap_num > 1:
            prev_end_turn = chap_start_turn - 1
            followups.append(_format_chapter_opener(chap_num, prev_end_turn, seed_row["prompt"]))

        chap_ref = f"Chapter {chap_num} (Turn {chap_start_turn})"
        # 6 distinct pillar-specific deepening turns for this chapter (gcd(7, 15)=1 cycles all 15 facets)
        for step in range(6):
            facet_idx = (chap_idx_0 * 7 + step) % n_facets
            core_task = facets[facet_idx].format(chap_ref=chap_ref)
            if chap_num > 1 and step == 5:
                cross_note = (
                    f" Explicitly test whether any theorem, counterexample, or invariant from "
                    f"Chapters 1-{chap_num - 1} (Turns 1-{chap_start_turn - 1}) transfers to or breaks on {chap_ref}."
                )
            else:
                cross_note = ""
            followups.append(f"Do not restate {chap_ref}. {core_task}{cross_note} {EXHAUSTIVE_MANDATE}")

        # 7th deepening turn of each chapter: dedicated errata audit + cross-chapter long-range synthesis
        chap_end_turn = chap_start_turn + 6
        if chap_num == 1:
            synth = (
                f"Conduct an exhaustive cross-turn technical audit across Turns 1-{chap_end_turn} of Chapter 1: "
                f"check every lemma, invariant, edge case, complexity/error bound, and code detail introduced so far "
                f"for hidden contradictions or gaps, fix every defect explicitly by turn number, and produce a "
                f"hardened unified synthesis of Chapter 1. {EXHAUSTIVE_MANDATE}"
            )
        else:
            synth = (
                f"Conduct a full cross-chapter reconciliation and long-range synthesis bridging Chapter {chap_num} "
                f"(Turns {chap_start_turn}-{chap_end_turn}) with ALL earlier Chapters 1-{chap_num - 1} "
                f"(Turns 1-{chap_start_turn - 1}): (1) audit every claim, proof, bound, and invariant across "
                f"Chapters 1-{chap_num} for subtle inconsistencies, citing exact Chapter and Turn numbers; "
                f"(2) identify shared deep abstractions and sharpest divergences between Chapter 1 and Chapter {chap_num}; "
                f"(3) synthesize one unified, hardened technical framework spanning all {chap_num} chapters. "
                f"{EXHAUSTIVE_MANDATE}"
            )
        followups.append(synth)

    expected_n = len(chapter_seeds) * TURNS_PER_CHAPTER - 1
    if len(followups) != expected_n:
        raise RuntimeError(f"Expected {expected_n} followups, built {len(followups)}")
    if len(set(followups)) != len(followups):
        raise RuntimeError(f"Duplicate follow-up prompt within session for pillar {pillar!r}")
    return followups


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed-queue-jsonl", type=Path, required=True)
    ap.add_argument("--seed-receipt-json", type=Path, required=True)
    ap.add_argument(
        "--seed-manifest-json",
        type=Path,
        required=True,
        help="Independent builder release manifest binding both seed queue SHA-256 and seed receipt SHA-256",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--reasoning-effort", choices=sorted(ALLOWED_EFFORTS), default="xhigh")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    t0 = time.time()
    for p in (
        args.seed_queue_jsonl,
        args.seed_receipt_json,
        args.seed_manifest_json,
        args.out_dir,
        args.held_dir,
        args.model_dir,
    ):
        _assert_no_symlinks(p)
    for inp in (args.seed_queue_jsonl, args.seed_receipt_json, args.seed_manifest_json, args.held_dir, args.model_dir):
        if _paths_overlap_either_direction(args.out_dir, inp):
            raise ValueError(f"Output dir {args.out_dir} overlaps input {inp}")

    # Single-read O_NOFOLLOW verification of seed queue + receipt + independent manifest
    seed_bytes = _read_regular_file_bytes(args.seed_queue_jsonl)
    seed_sha = hashlib.sha256(seed_bytes).hexdigest()
    receipt_bytes = _read_regular_file_bytes(args.seed_receipt_json)
    receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
    manifest_bytes = _read_regular_file_bytes(args.seed_manifest_json)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    seed_receipt = _strict_json_loads(receipt_bytes.decode("utf-8"))
    seed_manifest = _strict_json_loads(manifest_bytes.decode("utf-8"))
    if not isinstance(seed_receipt, dict) or not isinstance(seed_manifest, dict):
        raise ValueError("Seed receipt and manifest must be JSON objects")
    if seed_manifest.get("active_queue_sha256") != seed_sha:
        raise RuntimeError(
            f"Seed queue SHA mismatch vs manifest: actual={seed_sha} manifest={seed_manifest.get('active_queue_sha256')!r}"
        )
    if seed_manifest.get("receipt_sha256") != receipt_sha:
        raise RuntimeError(
            f"Seed receipt SHA mismatch vs manifest: actual={receipt_sha} manifest={seed_manifest.get('receipt_sha256')!r}"
        )
    if seed_receipt.get("out_queue_sha256") != seed_sha:
        raise RuntimeError(
            f"Seed queue SHA mismatch vs receipt: actual={seed_sha} receipt={seed_receipt.get('out_queue_sha256')!r}"
        )

    seed_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for lineno, raw_ln in enumerate(seed_bytes.decode("utf-8").splitlines(), 1):
        s = raw_ln.strip()
        if not s:
            raise ValueError(f"{args.seed_queue_jsonl}:{lineno}: blank line")
        row = _strict_json_loads(s)
        if not isinstance(row, dict):
            raise ValueError(f"{args.seed_queue_jsonl}:{lineno}: non-object row")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in seen_ids:
            raise ValueError(f"{args.seed_queue_jsonl}:{lineno}: missing or duplicate id={rid!r}")
        seen_ids.add(rid)
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{args.seed_queue_jsonl}:{lineno}: missing prompt")
        for req_k in ("orig_id", "source", "prompt_sha256", "raw_prompt_sha256"):
            val = row.get(req_k)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{args.seed_queue_jsonl}:{lineno}: missing {req_k!r}")
        if not HEX64_RE.match(row["prompt_sha256"]) or not HEX64_RE.match(row["raw_prompt_sha256"]):
            raise ValueError(f"{args.seed_queue_jsonl}:{lineno}: non-64-hex prompt SHA field")
        if _norm_prompt_sha(prompt) != row["prompt_sha256"]:
            raise ValueError(f"{args.seed_queue_jsonl}:{lineno}: prompt_sha256 mismatch")
        if row.get("strip_system_in_pack") not in (False, None):
            raise ValueError(f"{args.seed_queue_jsonl}:{lineno}: unexpected strip_system_in_pack")
        if _row_has_secret(prompt):
            raise RuntimeError(f"{args.seed_queue_jsonl}:{lineno}: seed prompt matched secret scanner")
        seed_rows.append(row)

    if len(seed_rows) != int(seed_receipt.get("total_rows", -1)):
        raise RuntimeError(
            f"Seed row count {len(seed_rows)} != receipt total_rows {seed_receipt.get('total_rows')!r}"
        )

    decontam, fast_tok, jinja_tmpl, vocab_size, verified_v3 = _load_verified_v3_and_renderer(
        args.held_dir, args.model_dir
    )

    # Pre-measure exact Turn 0 length and worst-case wrapped Chapter 2+ opener length BEFORE
    # assigning seeds to chapters so a valid <=8K Turn 0 seed can NEVER abort a later chapter opener.
    max_chapters_any = max(int(sp["chapters_per_session"]) for sp in BAND_SPECS.values())
    worst_prev_end = (max_chapters_any - 1) * TURNS_PER_CHAPTER
    seed_t0_ids: dict[str, list[int]] = {}
    seed_t0_len: dict[str, int] = {}
    seed_can_open_later: dict[str, bool] = {}
    for r in seed_rows:
        sid = str(r["id"]).strip()
        p_ids_0 = _render_turn0_ids_strict(fast_tok, jinja_tmpl, r["prompt"], args.reasoning_effort)
        if len(p_ids_0) < 20 or len(p_ids_0) > MAX_SEED_PROMPT_TOKENS:
            raise ValueError(
                f"Seed {sid!r} Turn 0 len {len(p_ids_0)} outside [20, {MAX_SEED_PROMPT_TOKENS}]"
            )
        seed_t0_ids[sid] = p_ids_0
        seed_t0_len[sid] = len(p_ids_0)
        worst_opener = _format_chapter_opener(max_chapters_any, worst_prev_end, r["prompt"])
        worst_body_ids = fast_tok.encode(worst_opener, add_special_tokens=False).ids
        # Wire frame is [200000, 200004] + body_ids + [200010] (+3 tokens); body must contain no special IDs
        opener_wire_len = len(worst_body_ids) + 3
        has_special = any(int(tid) >= 199998 for tid in worst_body_ids)
        can_open_later = (not has_special) and (opener_wire_len <= MAX_FOLLOWUP_TOKENS)
        # Guard against BPE digit-merge variance near the 8K boundary across all actual chapter numbers
        if can_open_later and opener_wire_len > MAX_FOLLOWUP_TOKENS - 16:
            for c_num in range(2, max_chapters_any + 1):
                c_txt = _format_chapter_opener(c_num, (c_num - 1) * TURNS_PER_CHAPTER, r["prompt"])
                c_ids = fast_tok.encode(c_txt, add_special_tokens=False).ids
                if len(c_ids) + 3 > MAX_FOLLOWUP_TOKENS or any(int(tid) >= 199998 for tid in c_ids):
                    can_open_later = False
                    break
        seed_can_open_later[sid] = can_open_later

    by_pillar: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in seed_rows:
        by_pillar[_resolve_pillar(r)].append(r)

    rng = random.Random(int(args.seed))
    band_sessions_raw: dict[str, list[tuple[str, list[dict[str, Any]]]]] = {
        "long_256k": [],
        "long_512k": [],
        "long_1m": [],
    }
    used_seed_ids_global: set[str] = set()

    for pillar in sorted(by_pillar.keys()):
        pool = by_pillar[pillar]
        later_ok = [s for s in pool if seed_can_open_later[str(s["id"]).strip()]]
        ch1_only = [s for s in pool if not seed_can_open_later[str(s["id"]).strip()]]
        usable_n = len(pool)
        while True:
            plan = _plan_pillar_sessions(usable_n, DEFAULT_BAND_SEED_SHARES)
            n_sess = sum(plan.values())
            need_later = sum(plan[b] * (BAND_SPECS[b]["chapters_per_session"] - 1) for b in plan)
            if need_later <= len(later_ok):
                break
            next_n = min(usable_n - 1, len(later_ok) + min(len(ch1_only), n_sess))
            if next_n <= 0:
                plan = {"long_256k": 0, "long_512k": 0, "long_1m": 0}
                break
            usable_n = next_n

        sess_meta: list[tuple[str, int, int]] = []
        for band in ("long_1m", "long_512k", "long_256k"):
            c_n = BAND_SPECS[band]["chapters_per_session"]
            tgt = BAND_SPECS[band]["target_tokens"]
            for _ in range(plan[band]):
                sess_meta.append((band, c_n, tgt))
        if not sess_meta:
            continue
        chap_groups = _partition_balanced_chapters(
            later_ok,
            ch1_only,
            [(m[1], m[2]) for m in sess_meta],
            seed_t0_len,
            rng,
        )
        for (band, _, _), c_seeds in zip(sess_meta, chap_groups):
            for s in c_seeds:
                sid = str(s["id"]).strip()
                if sid in used_seed_ids_global:
                    raise RuntimeError(f"Seed {sid!r} reused across sessions!")
                used_seed_ids_global.add(sid)
            band_sessions_raw[band].append((pillar, c_seeds))

    # Shuffle session execution order within each band so concurrent GPU streams mix all 8 pillars
    for band in band_sessions_raw:
        rng.shuffle(band_sessions_raw[band])

    band_rows_out: dict[str, list[dict[str, Any]]] = {}
    all_rows_out: list[dict[str, Any]] = []
    band_pillar_counts: dict[str, dict[str, int]] = {}
    turn0_lengths: list[int] = []
    followup_lengths: list[int] = []
    session_user_fracs: list[float] = []
    followup_cache: dict[str, list[int]] = {}

    for band in ("long_256k", "long_512k", "long_1m"):
        spec = BAND_SPECS[band]
        out_list: list[dict[str, Any]] = []
        p_ctr: collections.Counter[str] = collections.Counter()

        for pillar, chap_seeds in band_sessions_raw[band]:
            base_row = chap_seeds[0]
            p_ids_0 = seed_t0_ids[str(base_row["id"]).strip()]
            if decontam.is_contaminated(p_ids_0):
                raise RuntimeError(f"Seed {base_row['id']!r} contaminated against public_long1_v3!")

            fu_texts = _build_multichapter_followups(pillar, chap_seeds)
            fu_ids_list: list[list[int]] = []
            for ft in fu_texts:
                if _row_has_secret(ft):
                    raise RuntimeError(f"Follow-up text on {base_row['id']!r} tripped secret scanner!")
                cached = followup_cache.get(ft)
                if cached is None:
                    wire = _encode_and_verify_followup_ids(
                        fast_tok, jinja_tmpl, ft, args.reasoning_effort, verify_jinja=True
                    )
                    if any(t < 0 or t >= vocab_size for t in wire):
                        raise RuntimeError(f"Out-of-range follow-up token ID on {base_row['id']!r}")
                    if decontam.is_contaminated(wire):
                        raise RuntimeError(f"Follow-up turn on {base_row['id']!r} contaminated against public_long1_v3!")
                    followup_cache[ft] = wire
                    cached = wire
                fu_ids_list.append(cached)
                followup_lengths.append(len(cached))

            if fu_ids_list and decontam.is_contaminated(p_ids_0 + fu_ids_list[0]):
                raise RuntimeError(f"Boundary Turn 0 + Turn 1 on {base_row['id']!r} contaminated against v3!")

            total_user_toks = len(p_ids_0) + sum(len(x) for x in fu_ids_list)
            user_frac = total_user_toks / float(spec["target_tokens"])
            if user_frac > MAX_SESSION_USER_FRACTION:
                raise RuntimeError(
                    f"Session {base_row['id']!r} ({band}/{pillar}) total user tokens {total_user_toks} "
                    f"({100.0 * user_frac:.1f}% of target {spec['target_tokens']}) exceeds "
                    f"{100.0 * MAX_SESSION_USER_FRACTION:.1f}% cap!"
                )
            session_user_fracs.append(user_frac)

            fu_sha = hashlib.sha256(
                json.dumps(fu_ids_list, separators=(",", ":")).encode("utf-8")
            ).hexdigest()

            out_row = dict(base_row)
            out_row["pillar"] = pillar
            out_row["context_band"] = band
            out_row["is_smoke_queue"] = False
            out_row["reasoning_effort"] = args.reasoning_effort
            out_row["multiturn"] = True
            out_row["multichapter"] = True
            out_row["turns_per_chapter"] = TURNS_PER_CHAPTER
            out_row["num_chapters"] = len(chap_seeds)
            out_row["chapter_seed_ids"] = [str(s["id"]) for s in chap_seeds]
            out_row["chapter_sources"] = [str(s["source"]) for s in chap_seeds]
            out_row["chapter_prompt_sha256s"] = [str(s["prompt_sha256"]) for s in chap_seeds]
            out_row["chapter_raw_prompt_sha256s"] = [str(s["raw_prompt_sha256"]) for s in chap_seeds]
            out_row["strip_system_in_pack"] = False
            out_row["turn0_prompt_tokens"] = len(p_ids_0)
            out_row["turn0_prompt_ids_sha256"] = hashlib.sha256(
                json.dumps(p_ids_0, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            out_row["total_planned_user_tokens"] = total_user_toks
            out_row["target_tokens"] = int(spec["target_tokens"])
            out_row["min_turns"] = int(spec["min_turns"])
            out_row["max_turns"] = int(spec["max_turns"])
            out_row["min_keep_tokens"] = int(spec["min_keep_tokens"])
            out_row["followup_prompts"] = fu_texts
            out_row["followup_token_ids"] = fu_ids_list
            out_row["followup_sha256"] = fu_sha

            serialized = json.dumps(out_row, ensure_ascii=False, allow_nan=False)
            if _row_has_secret(serialized):
                raise RuntimeError(f"Output row {base_row['id']!r} tripped secret scanner!")

            out_list.append(out_row)
            all_rows_out.append(out_row)
            p_ctr[pillar] += 1
            turn0_lengths.append(len(p_ids_0))

        band_rows_out[band] = out_list
        band_pillar_counts[band] = dict(sorted(p_ctr.items()))

    if not all_rows_out:
        raise RuntimeError(
            "Seed pool could not form any valid multi-chapter session "
            "(insufficient later-opener-eligible seeds per pillar)."
        )

    shortest_two = sorted(all_rows_out, key=lambda r: int(r["turn0_prompt_tokens"]))[:2]
    smoke_rows: list[dict[str, Any]] = []
    for base in shortest_two:
        sr = dict(base)
        sr["id"] = f"smoke2t_{base['id']}"
        sr["context_band"] = "smoke_1m_2turns"
        sr["is_smoke_queue"] = True
        sr["target_tokens"] = 1_000_000
        sr["min_turns"] = 2
        sr["max_turns"] = 2
        sr["min_keep_tokens"] = 1
        sr["multichapter"] = False
        sr["turns_per_chapter"] = TURNS_PER_CHAPTER
        sr["num_chapters"] = 1
        sr["chapter_seed_ids"] = list(base["chapter_seed_ids"][:1])
        sr["chapter_sources"] = list(base["chapter_sources"][:1])
        sr["chapter_prompt_sha256s"] = list(base["chapter_prompt_sha256s"][:1])
        sr["chapter_raw_prompt_sha256s"] = list(base["chapter_raw_prompt_sha256s"][:1])
        sr["followup_prompts"] = base["followup_prompts"][:1]
        sr["followup_token_ids"] = base["followup_token_ids"][:1]
        sr["total_planned_user_tokens"] = int(sr["turn0_prompt_tokens"]) + sum(
            len(x) for x in sr["followup_token_ids"]
        )
        sr["followup_sha256"] = hashlib.sha256(
            json.dumps(sr["followup_token_ids"], separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if _row_has_secret(json.dumps(sr, ensure_ascii=False, allow_nan=False)):
            raise RuntimeError(f"Smoke row {sr['id']!r} tripped secret scanner!")
        smoke_rows.append(sr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _assert_no_symlinks(args.out_dir)

    published_files: dict[str, dict[str, Any]] = {}
    file_plan: list[tuple[str, list[dict[str, Any]]]] = [
        ("longctx_multiturn_all.jsonl", all_rows_out),
        ("longctx_256k.jsonl", band_rows_out["long_256k"]),
        ("longctx_512k.jsonl", band_rows_out["long_512k"]),
        ("longctx_1m.jsonl", band_rows_out["long_1m"]),
        ("smoke_1m_2rows.jsonl", smoke_rows),
    ]
    for fname, rlist in file_plan:
        if not rlist:
            continue
        blob = ("\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rlist) + "\n").encode("utf-8")
        fsha = hashlib.sha256(blob).hexdigest()
        out_p = args.out_dir / fname
        _atomic_write_bytes_dirfd(out_p, blob)
        published_files[fname] = {
            "path": str(out_p),
            "rows": len(rlist),
            "bytes": len(blob),
            "sha256": fsha,
        }

    turn0_lengths.sort()
    followup_lengths.sort()
    session_user_fracs.sort()
    receipt = {
        "mode": "build-longctx-multiturn-queue",
        "layout": "multichapter_same_pillar",
        "seed_queue_jsonl": str(args.seed_queue_jsonl),
        "seed_queue_sha256": seed_sha,
        "seed_receipt_json": str(args.seed_receipt_json),
        "seed_receipt_sha256": receipt_sha,
        "seed_manifest_json": str(args.seed_manifest_json),
        "seed_manifest_sha256": manifest_sha,
        "reasoning_effort": args.reasoning_effort,
        "total_seeds_input": len(seed_rows),
        "total_seeds_used_disjoint": len(used_seed_ids_global),
        "total_sessions": len(all_rows_out),
        "band_session_counts": {b: len(band_rows_out[b]) for b in ("long_256k", "long_512k", "long_1m")},
        "band_specs": BAND_SPECS,
        "band_pillar_counts": band_pillar_counts,
        "turn0_prompt_tokens": {
            "min": turn0_lengths[0],
            "p50": turn0_lengths[len(turn0_lengths) // 2],
            "p90": turn0_lengths[int(0.90 * (len(turn0_lengths) - 1))],
            "max": turn0_lengths[-1],
        },
        "followup_wire_tokens": {
            "unique_templates": len(followup_cache),
            "min": followup_lengths[0],
            "p50": followup_lengths[len(followup_lengths) // 2],
            "max": followup_lengths[-1],
        },
        "planned_user_fraction_of_target": {
            "min": round(session_user_fracs[0], 4),
            "p50": round(session_user_fracs[len(session_user_fracs) // 2], 4),
            "max": round(session_user_fracs[-1], 4),
        },
        "published_files": published_files,
        "verified_v3_files": verified_v3,
        "wall_s": round(time.time() - t0, 2),
    }
    rec_bytes = (json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write_bytes_dirfd(args.out_dir / "LONGCTX_QUEUE_RECEIPT.json", rec_bytes)

    sys.stdout.write(json.dumps(receipt, indent=2) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
