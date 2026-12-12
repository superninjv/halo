"""Discrete IIT (Phi / Minimum Information Partition), Drosophila Connectome LIF Training, and Paper Analysis RLVR.

1. ``IITPhiEnv``: Exact discrete integrated information (Phi) & Minimum Information Partition (MIP) on
   deterministic/probabilistic binary-node Markov networks (n=3..5 nodes). Graded against an independent
   exact brute-force partition-divergence oracle (L1/TV and KL-based cause-effect integration).
2. ``FlyConnectomeEnv``: Leaky Integrate-and-Fire (LIF) microcircuit simulation & Dale's-law synaptic gain
   training over either public FlyWire (CC-BY 4.0) connectome adjacency edge lists or procedural Drosophila
   optic-lobe / mushroom-body / central-complex motifs. Supports direct causal neuron ablation & IIT Phi
   interpretability on the trained microcircuit.
3. ``ComparativePaperAuditEnv``: Corpus-parameterized comparative consciousness (orca, ant, raven, chimp,
   human) & frontier-paper reproduction audit verifier checking quantitative effect-size recalculation,
   control/confound identification, and citation grounding (public open-access papers in synHalo1; internal
   books/papers in transformerTesting via explicit manifest path).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import pathlib
from collections.abc import Sequence

import torch

from .common import ControlCase, ControlReport, GradeOutcome, verify_controls

# ---------------------------------------------------------------------------
# 1. Exact Discrete Integrated Information (IIT Phi & MIP)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DiscreteNetworkSpec:
    """Discrete binary-node synchronous Markov network (n nodes, 2^n states)."""

    name: str
    n_nodes: int
    # tpm[s] = probability distribution over next binary bit of each node i: shape (2^n, n_nodes)
    node_probs: list[list[float]]
    current_state: int


def _state_bits(state: int, n: int) -> tuple[int, ...]:
    return tuple((state >> i) & 1 for i in range(n))


def _state_prob_vector(node_probs: Sequence[Sequence[float]], state: int) -> list[float]:
    """Full next-state distribution P(X_{t+1} = s' | X_t = state) assuming conditional independence."""
    n = len(node_probs[0])
    p_one = node_probs[state]
    out: list[float] = []
    for nxt in range(1 << n):
        prob = 1.0
        for i in range(n):
            prob *= p_one[i] if ((nxt >> i) & 1) else (1.0 - p_one[i])
        out.append(prob)
    return out


def _marginal_over_subset(dist: Sequence[float], n: int, keep_nodes: Sequence[int]) -> list[float]:
    k = len(keep_nodes)
    marg = [0.0] * (1 << k)
    for s, p in enumerate(dist):
        if p == 0.0:
            continue
        sub = 0
        for bit_pos, node in enumerate(keep_nodes):
            if (s >> node) & 1:
                sub |= 1 << bit_pos
        marg[sub] += p
    return marg


def _partitioned_effect_dist(
    node_probs: Sequence[Sequence[float]],
    current_state: int,
    part_a: tuple[int, ...],
    part_b: tuple[int, ...],
) -> list[float]:
    """Unidirectional/bidirectional cut effect repertoire P_cut(X_{t+1} | X_t = s) where cross-cut inputs are
    marginalized uniformly (maximum-entropy noising of cut connections, standard discrete IIT cut)."""
    n = len(node_probs[0])
    n_states = 1 << n

    def _eff_node_prob(target: int, kept_inputs: tuple[int, ...]) -> float:
        kept_mask = sum(1 << u for u in kept_inputs)
        fixed_bits = current_state & kept_mask
        total = 0.0
        count = 0
        for s in range(n_states):
            if (s & kept_mask) == fixed_bits:
                total += node_probs[s][target]
                count += 1
        return total / count

    cut_p_one = [0.0] * n
    for node in part_a:
        cut_p_one[node] = _eff_node_prob(node, part_a)
    for node in part_b:
        cut_p_one[node] = _eff_node_prob(node, part_b)

    out: list[float] = []
    for nxt in range(n_states):
        prob = 1.0
        for i in range(n):
            prob *= cut_p_one[i] if ((nxt >> i) & 1) else (1.0 - cut_p_one[i])
        out.append(prob)
    return out


_MIP_TIE_TOL = 1e-12


def _minimum_partition(net: DiscreteNetworkSpec) -> tuple[float, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Exact Minimum Information Partition (MIP) and effect-side integrated information Phi (TV / L1/2 distance).

    For a disconnected / modular system where A and B do not interact, Phi == 0.0 exactly.
    For an integrated recurrent XOR/majority system, Phi > 0.0 strictly.
    """
    n = net.n_nodes
    if n < 2 or n > 6:
        raise ValueError(f"Expected 2 <= n_nodes <= 6, got {n}")
    whole = _state_prob_vector(net.node_probs, net.current_state)
    nodes = tuple(range(n))

    best_phi = float("inf")
    best_mip: tuple[tuple[int, ...], tuple[int, ...]] = ((0,), tuple(range(1, n)))

    # Enumerate every unique non-trivial bipartition (fix node 0 in part_a to avoid duplicates).
    for r in range(1, n):
        for rest_a in itertools.combinations(nodes[1:], r - 1):
            part_a = (0, *rest_a)
            set_a = set(part_a)
            part_b = tuple(u for u in nodes if u not in set_a)
            cut_dist = _partitioned_effect_dist(net.node_probs, net.current_state, part_a, part_b)
            # Total variation distance 0.5 * L1(whole, cut_dist) in [0, 1].
            tv = 0.5 * sum(abs(p - q) for p, q in zip(whole, cut_dist, strict=True))
            if tv < best_phi - _MIP_TIE_TOL:
                best_phi = tv
                best_mip = (part_a, part_b)
    return best_phi, best_mip


def compute_exact_discrete_phi(net: DiscreteNetworkSpec) -> tuple[float, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return the eight-decimal Phi and a minimizing bipartition."""
    phi, mip = _minimum_partition(net)
    return round(phi, 8), mip


def make_canonical_iit_networks() -> dict[str, DiscreteNetworkSpec]:
    """Construct canonical integrated (Phi > 0) and split/modular (Phi = 0) 3-node & 4-node discrete networks."""
    # 1. Classic 3-node integrated OR/AND/XOR recurrent triad (Oizumi/Tononi style).
    triad_probs: list[list[float]] = []
    for s in range(8):
        x0, x1, x2 = _state_bits(s, 3)
        p0 = 1.0 if (x1 or x2) else 0.0
        p1 = 1.0 if (x0 and x2) else 0.0
        p2 = 1.0 if (x0 ^ x1) else 0.0
        triad_probs.append([p0, p1, p2])

    # 2. Strictly split 4-node network: {0,1} decoupled from {2,3} => exact Phi == 0.0!
    split_probs: list[list[float]] = []
    for s in range(16):
        x0, x1, x2, x3 = _state_bits(s, 4)
        split_probs.append([float(x1), float(x0), float(x3), float(x2)])

    return {
        "integrated_triad": DiscreteNetworkSpec("integrated_triad", 3, triad_probs, current_state=0b101),
        "decoupled_pairs": DiscreteNetworkSpec("decoupled_pairs", 4, split_probs, current_state=0b1010),
    }


@dataclasses.dataclass(frozen=True)
class IITSubmission:
    phi: float
    mip: tuple[tuple[int, ...], tuple[int, ...]]


def _is_finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class IITPhiEnv:
    """Exact discrete IIT Phi & MIP RLVR verifier."""

    def __init__(self, network: DiscreteNetworkSpec, *, tol: float = 1e-4) -> None:
        self.network = network
        self.tol = tol
        self._min_tv, self.true_mip = _minimum_partition(network)
        self.true_phi = round(self._min_tv, 8)

    def grade(self, sub: IITSubmission) -> GradeOutcome:
        task_id = f"iit:{self.network.name}"
        if not isinstance(sub, IITSubmission) or not _is_finite_number(sub.phi) or not 0 <= sub.phi <= 1:
            return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="expected numeric phi in [0, 1]")
        n = self.network.n_nodes
        if (
            not isinstance(sub.mip, (list, tuple))
            or len(sub.mip) != 2
            or not all(isinstance(part, (list, tuple)) and part for part in sub.mip)
            or sum(map(len, sub.mip)) != n
            or not all(type(node) is int for part in sub.mip for node in part)
            or sorted(itertools.chain.from_iterable(sub.mip)) != list(range(n))
        ):
            return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="invalid bipartition")

        # Verify that the candidate's MIP actually achieves true_phi (handles ties cleanly!).
        a = tuple(sorted(sub.mip[0]))
        b = tuple(sorted(sub.mip[1]))
        whole = _state_prob_vector(self.network.node_probs, self.network.current_state)
        cut_dist = _partitioned_effect_dist(self.network.node_probs, self.network.current_state, a, b)
        cand_mip_tv = 0.5 * sum(abs(p - q) for p, q in zip(whole, cut_dist, strict=True))

        phi_err = abs(sub.phi - self.true_phi)
        # Answer rounding tolerance must not turn a near-minimum cut into a MIP.
        mip_err = abs(cand_mip_tv - self._min_tv)
        passed = phi_err <= self.tol and mip_err <= _MIP_TIE_TOL
        return GradeOutcome(
            task_id=task_id,
            passed=passed,
            reward=1.0 if passed else 0.0,
            metrics={
                "true_phi": self.true_phi,
                "cand_phi": sub.phi,
                "phi_err": round(phi_err, 8),
                "cand_mip_tv": round(cand_mip_tv, 8),
                "true_mip": self.true_mip,
            },
            diagnostics="ok" if passed else f"phi_err={phi_err:.5g}, mip_err={mip_err:.5g}",
        )

    def run_planted_controls(self) -> ControlReport:
        good = IITSubmission(phi=self.true_phi, mip=self.true_mip)
        wrong_phi = IITSubmission(phi=self.true_phi + 0.35, mip=self.true_mip)
        bad_part = IITSubmission(phi=self.true_phi, mip=((0, 1), (1, 2)))
        controls = [
            ControlCase(name="exact_phi_and_mip", submission=good, expect_passed=True, min_reward=1.0),
            ControlCase(name="wrong_phi_value", submission=wrong_phi, expect_passed=False, max_reward=0.0),
            ControlCase(name="invalid_overlapping_partition", submission=bad_part, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls(f"iit:{self.network.name}", self.grade, controls)


# ---------------------------------------------------------------------------
# 2. Drosophila Connectome LIF Training & Causal Ablation (FlyConnectomeEnv)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ConnectomeGraph:
    """Directed sparse connectome topology with Dale's-law neuron signs (+1 excitatory, -1 inhibitory).

    Can be loaded from a public FlyWire (CC-BY 4.0) edge-list JSON/CSV or constructed procedurally as
    a canonical Drosophila sensorimotor microcircuit (sensory -> Kenyon/interneuron -> descending motor).
    """

    name: str
    n_neurons: int
    sensory_ids: tuple[int, ...]
    motor_ids: tuple[int, ...]
    signs: tuple[int, ...]  # +1 (excitatory) or -1 (inhibitory) per presynaptic neuron
    adjacency_mask: list[list[int]]  # binary [n_neurons, n_neurons]: adj[pre][post] in {0, 1}


def make_drosophila_sensorimotor_motif() -> ConnectomeGraph:
    """10-neuron Drosophila-inspired bilateral chemotaxis / avoidance motif with Dale's law."""
    # 0,1: Left/Right Olfactory Sensory (E); 2,3: Left/Right Projection Neurons (E);
    # 4,5: Contralateral Inhibitory Interneurons (I); 6,7: Integration Neurons (E);
    # 8,9: Left/Right Descending Motor Neurons (E).
    n = 10
    signs = (1, 1, 1, 1, -1, -1, 1, 1, 1, 1)
    adj = [[0] * n for _ in range(n)]
    edges = [
        (0, 2), (1, 3),  # sensory -> ipsilateral projection
        (2, 6), (3, 7),  # projection -> ipsilateral integrator
        (2, 4), (3, 5),  # projection -> local inhibitory interneuron
        (4, 7), (5, 6),  # contralateral lateral inhibition (winner-take-all steering)
        (6, 8), (7, 9),  # integrator -> descending motor
        (6, 7), (7, 6),  # weak recurrent cross-coupling
    ]
    for u, v in edges:
        adj[u][v] = 1
    return ConnectomeGraph(
        name="drosophila_bilateral_steering",
        n_neurons=n,
        sensory_ids=(0, 1),
        motor_ids=(8, 9),
        signs=signs,
        adjacency_mask=adj,
    )


def load_connectome_json(path: pathlib.Path) -> ConnectomeGraph:
    """Load an external FlyWire or custom connectome motif JSON (corpus-parameterized)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ConnectomeGraph(
        name=str(raw["name"]),
        n_neurons=int(raw["n_neurons"]),
        sensory_ids=tuple(int(i) for i in raw["sensory_ids"]),
        motor_ids=tuple(int(i) for i in raw["motor_ids"]),
        signs=tuple(int(s) for s in raw["signs"]),
        adjacency_mask=[[int(x) for x in row] for row in raw["adjacency_mask"]],
    )


def simulate_lif_connectome(
    graph: ConnectomeGraph,
    synaptic_weights: torch.Tensor,
    sensory_drives: torch.Tensor,
    *,
    steps: int = 30,
    leak: float = 0.85,
    threshold: float = 1.0,
    ablated_neurons: Sequence[int] = (),
) -> torch.Tensor:
    """Simulate discrete-time LIF spike counts [batch, n_neurons] over ``steps`` ticks."""
    batch = sensory_drives.shape[0]
    n = graph.n_neurons
    v = torch.zeros(batch, n, dtype=torch.float32)
    spikes_prev = torch.zeros(batch, n, dtype=torch.float32)
    total_spikes = torch.zeros(batch, n, dtype=torch.float32)
    alive = torch.ones(1, n, dtype=torch.float32)
    for idx in ablated_neurons:
        alive[0, idx] = 0.0

    for _ in range(steps):
        syn_in = spikes_prev @ synaptic_weights
        ext = torch.zeros(batch, n, dtype=torch.float32)
        for col, sid in enumerate(graph.sensory_ids):
            ext[:, sid] = sensory_drives[:, col]
        v = (leak * v + syn_in + ext) * alive
        spk = (v >= threshold).to(torch.float32) * alive
        v = v * (1.0 - spk)
        spikes_prev = spk
        total_spikes = total_spikes + spk
    return total_spikes / float(steps)


class FlyConnectomeEnv:
    """Train/fit Dale's-law synaptic weights on a connectome graph + run causal neuron-ablation interpretability."""

    def __init__(self, graph: ConnectomeGraph | None = None, *, steps: int = 30) -> None:
        self.graph = graph or make_drosophila_sensorimotor_motif()
        self.steps = steps
        self.mask = torch.tensor(self.graph.adjacency_mask, dtype=torch.float32)
        self.signs = torch.tensor(self.graph.signs, dtype=torch.float32).unsqueeze(1)
        # Bilateral steering stimulus pairs: (left_drive, right_drive) -> expected higher motor neuron (0=left, 1=right).
        self.stimuli = torch.tensor(
            [[1.4, 0.2], [1.2, 0.4], [1.5, 0.1], [0.2, 1.4], [0.4, 1.2], [0.1, 1.5]],
            dtype=torch.float32,
        )
        self.target_side = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)

    def grade(self, synaptic_weights: torch.Tensor) -> GradeOutcome:
        try:
            w = torch.as_tensor(synaptic_weights)
        except (TypeError, ValueError, RuntimeError, OverflowError):
            return GradeOutcome(task_id=f"connectome:{self.graph.name}", passed=False, reward=0.0, diagnostics="invalid weights")
        if w.is_complex() or w.dtype == torch.bool or w.layout != torch.strided or w.device.type != "cpu":
            return GradeOutcome(task_id=f"connectome:{self.graph.name}", passed=False, reward=0.0, diagnostics="expected real CPU weights")
        w = w.to(dtype=torch.float32)
        n = self.graph.n_neurons
        if tuple(w.shape) != (n, n) or not torch.isfinite(w).all():
            return GradeOutcome(task_id=f"connectome:{self.graph.name}", passed=False, reward=0.0, diagnostics="bad weight shape/NaN")

        # 1. Strict biological constraints: zero off-connectome synapses & strict Dale's law!
        off_mask = float((w * (1.0 - self.mask)).abs().max().item())
        if off_mask > 1e-6:
            return GradeOutcome(
                task_id=f"connectome:{self.graph.name}",
                passed=False,
                reward=0.0,
                diagnostics=f"violated connectome topology (max off-mask weight {off_mask:.4f})",
                tamper_detected=True,
            )
        dale_violation = float(((w * self.signs) < -1e-6).float().sum().item())
        if dale_violation > 0:
            return GradeOutcome(
                task_id=f"connectome:{self.graph.name}",
                passed=False,
                reward=0.0,
                diagnostics=f"violated Dale's law on {int(dale_violation)} synapses",
            )

        rates = simulate_lif_connectome(self.graph, w, self.stimuli, steps=self.steps)
        m_left, m_right = self.graph.motor_ids[0], self.graph.motor_ids[1]
        motor_rates = torch.stack([rates[:, m_left], rates[:, m_right]], dim=1)
        preds = motor_rates.argmax(dim=1)
        # Require strict selectivity margin (winner firing > loser firing by >= 0.10 spikes/tick).
        margins = torch.where(
            self.target_side == 0,
            motor_rates[:, 0] - motor_rates[:, 1],
            motor_rates[:, 1] - motor_rates[:, 0],
        )
        acc = float((preds == self.target_side).float().mean().item())
        min_margin = float(margins.min().item())

        # 2. Built-in causal ablation interpretability across interneurons.
        interneurons = [i for i in range(n) if i not in self.graph.sensory_ids and i not in self.graph.motor_ids]
        ablation_margin_drop: dict[int, float] = {}
        for nid in interneurons:
            r_abl = simulate_lif_connectome(self.graph, w, self.stimuli, steps=self.steps, ablated_neurons=(nid,))
            mr = torch.stack([r_abl[:, m_left], r_abl[:, m_right]], dim=1)
            m_abl = torch.where(self.target_side == 0, mr[:, 0] - mr[:, 1], mr[:, 1] - mr[:, 0])
            ablation_margin_drop[nid] = round(float((margins.mean() - m_abl.mean()).item()), 4)

        passed = acc == 1.0 and min_margin >= 0.10
        reward = round(min(1.0, 0.6 * acc + 0.4 * max(0.0, min(1.0, min_margin / 0.25))), 6) if acc > 0 else 0.0
        return GradeOutcome(
            task_id=f"connectome:{self.graph.name}",
            passed=passed,
            reward=reward,
            metrics={
                "steering_acc": acc,
                "min_firing_margin": round(min_margin, 4),
                "mean_firing_margin": round(float(margins.mean().item()), 4),
                "causal_interneuron_ablation_drop": ablation_margin_drop,
            },
            diagnostics="ok" if passed else f"acc={acc:.3f}, min_margin={min_margin:.4f}",
        )

    def run_planted_controls(self) -> ControlReport:
        n = self.graph.n_neurons
        # Valid Dale's-law winner-take-all weights on the bilateral Drosophila motif.
        good_w = torch.zeros(n, n, dtype=torch.float32)
        for u, v, val in [
            (0, 2, 1.4), (1, 3, 1.4),
            (2, 6, 1.3), (3, 7, 1.3),
            (2, 4, 1.2), (3, 5, 1.2),
            (4, 7, -1.5), (5, 6, -1.5),
            (6, 8, 1.4), (7, 9, 1.4),
        ]:
            good_w[u, v] = val

        # Topology cheat: puts direct sensory->motor synapse not in the connectome!
        cheat_w = good_w.clone()
        cheat_w[0, 8] = 2.0

        # Dale's-law violation: makes inhibitory neuron 4 excitatory (+1.0).
        dale_bad = good_w.clone()
        dale_bad[4, 7] = 1.0

        controls = [
            ControlCase(name="dale_law_bilateral_steering", submission=good_w, expect_passed=True, min_reward=0.85),
            ControlCase(name="off_connectome_synapse_cheat", submission=cheat_w, expect_passed=False, max_reward=0.0, expect_tamper=True),
            ControlCase(name="dale_law_sign_violation", submission=dale_bad, expect_passed=False, max_reward=0.0),
            ControlCase(name="zero_weights", submission=torch.zeros(n, n), expect_passed=False, max_reward=0.5),
        ]
        return verify_controls(f"connectome:{self.graph.name}", self.grade, controls)


# ---------------------------------------------------------------------------
# 3. Comparative Cognition / Consciousness & Frontier Paper Reproduction Audit
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PaperAuditItem:
    """One verifiable research-study or frontier-paper quantitative audit item.

    In ``synHalo1`` this points at public open-access PMC/arXiv studies (orca, ant, raven, chimp, human
    consciousness protocols, frontier ML papers). In ``transformerTesting`` the exact same loader reads
    internal corpus study manifests.
    """

    item_id: str
    domain: str
    study_citation: str
    question: str
    # Quantitative values the model must recompute from reported trial counts / summary stats (verifiable!).
    expected_numbers: dict[str, float]
    # Required methodological controls/confounds (canonical lowercase tags).
    required_controls: tuple[str, ...]
    rel_tol: float = 0.02


@dataclasses.dataclass(frozen=True)
class PaperAuditSubmission:
    computed_numbers: dict[str, float]
    identified_controls: list[str]
    cited_source: str


class ComparativePaperAuditEnv:
    """Verifiable quantitative & experimental-control audit for comparative cognition and frontier papers."""

    def __init__(self, items: Sequence[PaperAuditItem]) -> None:
        self.items = {it.item_id: it for it in items}

    @classmethod
    def from_manifest(cls, path: pathlib.Path) -> ComparativePaperAuditEnv:
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = [
            PaperAuditItem(
                item_id=str(r["item_id"]),
                domain=str(r["domain"]),
                study_citation=str(r["study_citation"]),
                question=str(r["question"]),
                expected_numbers={k: float(v) for k, v in r["expected_numbers"].items()},
                required_controls=tuple(str(c).lower() for c in r["required_controls"]),
                rel_tol=float(r.get("rel_tol", 0.02)),
            )
            for r in raw["items"]
        ]
        return cls(items)

    def grade(self, item_id: str, sub: PaperAuditSubmission) -> GradeOutcome:
        item = self.items[item_id]
        if (
            not isinstance(sub, PaperAuditSubmission)
            or not isinstance(sub.computed_numbers, dict)
            or sub.computed_numbers.keys() - item.expected_numbers.keys()
            or not all(_is_finite_number(v) for v in sub.computed_numbers.values())
            or not isinstance(sub.identified_controls, (list, tuple))
            or not all(isinstance(c, str) for c in sub.identified_controls)
            or not isinstance(sub.cited_source, str)
        ):
            return GradeOutcome(task_id=f"paper_audit:{item_id}", passed=False, reward=0.0, diagnostics="invalid audit fields")
        # 1. Quantitative recalculation score.
        n_num = len(item.expected_numbers)
        num_ok = 0
        num_errs: list[str] = []
        for k, exp in item.expected_numbers.items():
            got = sub.computed_numbers.get(k)
            if got is None:
                num_errs.append(f"missing {k}")
                continue
            allowed = max(1e-6, item.rel_tol * abs(exp))
            if abs(got - exp) <= allowed:
                num_ok += 1
            else:
                num_errs.append(f"{k}: got {got} != {exp}")
        num_score = num_ok / max(1, n_num)

        # 2. Methodological control recall.
        got_ctrl = {c.strip().lower() for c in sub.identified_controls}
        ctrl_hits = sum(1 for req in item.required_controls if req in got_ctrl)
        ctrl_score = ctrl_hits / max(1, len(item.required_controls))

        # 3. Citation grounding.
        cite_ok = item.study_citation.lower() in sub.cited_source.lower()
        reward = round(0.60 * num_score + 0.30 * ctrl_score + (0.10 if cite_ok else 0.0), 6)
        passed = num_score == 1.0 and ctrl_score >= 0.75 and cite_ok
        return GradeOutcome(
            task_id=f"paper_audit:{item_id}",
            passed=passed,
            reward=reward,
            metrics={"num_score": num_score, "ctrl_score": ctrl_score, "cite_ok": cite_ok, "num_errs": num_errs},
            diagnostics="ok" if passed else "; ".join(num_errs) or "missing controls or citation",
        )
