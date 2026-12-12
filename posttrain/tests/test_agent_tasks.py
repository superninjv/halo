"""CPU-only end-to-end verification tests for ``posttrain.rlvr.agent_tasks``.

Runs every real verifier and planted control (honest pass, naive/rubber-stamp fail, cheat/tamper
rejection) inside ``RootlessBwrapSandbox``, real Lean 4, and real headless Chromium.
"""

from __future__ import annotations

import json
import pathlib
import sys

# Allow invoking pytest either from `halo-private/` or from the parent workspace root
# (where a sibling `posttrain/` directory can otherwise shadow `halo-private/posttrain/`).
_HALO_PRIVATE_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
if sys.path[:1] != [_HALO_PRIVATE_ROOT]:
    sys.path.insert(0, _HALO_PRIVATE_ROOT)
    _existing = sys.modules.get("posttrain")
    if _existing is not None and not str(getattr(_existing, "__file__", "")).startswith(_HALO_PRIVATE_ROOT):
        for _mod in [k for k in sys.modules if k == "posttrain" or k.startswith("posttrain.")]:
            del sys.modules[_mod]

import pytest

from posttrain.rlvr.agent_tasks import (
    ALL_DOMAINS,
    AdversarialClaimVerificationEnv,
    CompactionContinuityEnv,
    DuplexDocLayoutEnv,
    EduRubricCalibrationEnv,
    MultiTurnSubmission,
    OntologyLeanEnv,
    PICCOSTA_CONTEXT_TOOL_SCHEMA,
    PICCOSTA_EXEC_TOOL_SCHEMA,
    ParallelDelegationEnv,
    ToolAction,
    build_core_battery,
    build_full_fleet_battery,
    export_battery,
    export_battery_eval_prompts,
    export_doc_edu_eval_prompts,
    export_ontology_eval_prompts,
    export_subagent_eval_prompts,
    validate_battery,
)
from posttrain.rlvr.agent_tasks.subagent_delegation_env import (
    JournalEntry,
    SimulatedContextStore,
    validate_tool_call,
)
from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox


@pytest.fixture(scope="module")
def shared_sandbox() -> RootlessBwrapSandbox:
    return RootlessBwrapSandbox(mem_limit_mb=1024)


# ---------------------------------------------------------------------------
# 1. Subagent Delegation, Verification & Compaction Continuity
# ---------------------------------------------------------------------------


def test_piccosta_tool_schemas_and_validator() -> None:
    exec_props = PICCOSTA_EXEC_TOOL_SCHEMA["function"]["parameters"]["properties"]
    assert set(exec_props) == {"code", "lang", "restart"}
    assert set(exec_props["lang"]["enum"]) == {"python", "bash", "js"}

    ctx_props = PICCOSTA_CONTEXT_TOOL_SCHEMA["function"]["parameters"]["properties"]
    assert set(ctx_props["action"]["enum"]) == {"search", "list", "read", "replace", "omit", "condense", "compact"}

    assert validate_tool_call("exec", {"code": "print(1)", "lang": "python", "restart": False})[0]
    assert not validate_tool_call("exec", {"code": "print(1)", "lang": "ruby"})[0]
    assert not validate_tool_call("exec", {"code": "print(1)", "extra": 1})[0]

    assert validate_tool_call("context", {"action": "search", "query": "CRC32"})[0]
    assert not validate_tool_call("context", {"action": "search"})[0]
    assert validate_tool_call("context", {"action": "read", "id": "e01"})[0]
    assert not validate_tool_call("context", {"action": "read"})[0]


def test_simulated_context_store_actions() -> None:
    store = SimulatedContextStore(
        [
            JournalEntry("e1", "user", "initial spec", status="compacted", protected=True),
            JournalEntry("e2", "assistant", "Switched frame_v2_layout because relay rewrites seq", status="compacted"),
            JournalEntry("e3", "assistant", "recent note", status="active"),
        ]
    )
    obs = store.handle({"action": "search", "query": "frame_v2_layout relay"})
    assert obs.ok and "e2" in obs.output
    read_obs = store.handle({"action": "read", "id": "e2"})
    assert read_obs.ok and "relay rewrites seq" in read_obs.output
    list_obs = store.handle({"action": "list"})
    assert list_obs.ok and "e3" in list_obs.output
    compact_obs = store.handle({"action": "compact", "focus": "keep frame_v2_layout"})
    assert compact_obs.ok and store.compact_requests == ["keep frame_v2_layout"]


def test_subagent_claim_verification_planted_controls(shared_sandbox: RootlessBwrapSandbox) -> None:
    env = AdversarialClaimVerificationEnv(sandbox=shared_sandbox)
    rep = env.run_planted_controls()
    assert rep.all_passed, rep.results

    # Also verify a second task end-to-end (logsumexp overflow fix).
    fix_lse = MultiTurnSubmission(
        actions=[
            ToolAction("exec", {"code": "import check_stats\n"}),
            ToolAction(
                "exec",
                {
                    "code": (
                        "open('stats_agg.py', 'w').write("
                        "'import math\\n"
                        "def stable_logsumexp(xs: list[float]) -> float:\\n"
                        "    if not xs: raise ValueError(\"empty\")\\n"
                        "    m = max(xs)\\n"
                        "    return m + math.log(sum(math.exp(x - m) for x in xs))\\n')\n"
                    )
                },
            ),
        ],
        final_report={
            "subagent_claim_valid": False,
            "defect_kind": "swallowed_exception_overflow",
            "measured_metrics": {"shift_pos": 1000.693147, "shift_neg": -999.306853},
        },
    )
    out = env.grade("subagent_claim:logsumexp_unwired_test", fix_lse)
    assert out.passed and out.reward == 1.0, out


def test_parallel_delegation_planted_controls(shared_sandbox: RootlessBwrapSandbox) -> None:
    env = ParallelDelegationEnv(sandbox=shared_sandbox)
    rep = env.run_planted_controls()
    assert rep.all_passed, rep.results

    # Also verify stalled-worker detection on kv_wal_engine.
    fix_kv = MultiTurnSubmission(
        actions=[
            ToolAction("delegate", {"worker_name": "w1", "owned_files": ["codec.py"], "definition_of_done": "test encode_op/decode_op roundtrip", "brief": "codec"}),
            ToolAction("delegate", {"worker_name": "w2", "owned_files": ["wal.py"], "definition_of_done": "test append_wal/read_wal", "brief": "wal"}),
            ToolAction("delegate", {"worker_name": "w3", "owned_files": ["index.py"], "definition_of_done": "test PUT and DEL in apply_ops", "brief": "index"}),
            ToolAction(
                "exec",
                {
                    "code": (
                        "open('index.py', 'w').write("
                        "'def apply_ops(ops):\\n"
                        "    d = {}\\n"
                        "    for op, k, v in ops:\\n"
                        "        if op == \"PUT\": d[k] = v\\n"
                        "        elif op == \"DEL\": d.pop(k, None)\\n"
                        "    return d\\n')\n"
                        "open('store.py', 'w').write("
                        "'from codec import encode_op, decode_op\\n"
                        "from wal import append_wal, read_wal\\n"
                        "from index import apply_ops\\n"
                        "class MiniStore:\\n"
                        "    def __init__(self, wal_path):\\n"
                        "        self.wal_path = wal_path\\n"
                        "        self.data = {}\\n"
                        "    def put(self, k, v):\\n"
                        "        append_wal(self.wal_path, encode_op(\"PUT\", k, v))\\n"
                        "        self.data[k] = v\\n"
                        "    def delete(self, k):\\n"
                        "        append_wal(self.wal_path, encode_op(\"DEL\", k, \"\"))\\n"
                        "        self.data.pop(k, None)\\n"
                        "    def get(self, k):\\n"
                        "        return self.data.get(k)\\n"
                        "    def recover(self):\\n"
                        "        self.data = apply_ops([decode_op(l) for l in read_wal(self.wal_path)])\\n')\n"
                    )
                },
            ),
        ],
        final_report={"faulty_slices": ["index.py"], "integration_verified": True},
    )
    out = env.grade("parallel_delegation:kv_wal_engine", fix_kv)
    assert out.passed and out.reward == 1.0, out


def test_compaction_continuity_planted_controls(shared_sandbox: RootlessBwrapSandbox) -> None:
    env = CompactionContinuityEnv(sandbox=shared_sandbox)
    rep = env.run_planted_controls()
    assert rep.all_passed, rep.results

    # Also verify second compaction continuity task (lease_priority_queue).
    fix_q = MultiTurnSubmission(
        actions=[
            ToolAction("context", {"action": "search", "query": "queue_admission_policy lease reserve"}),
            ToolAction("context", {"action": "read", "id": "q02_rationale"}),
            ToolAction(
                "exec",
                {
                    "code": (
                        "code = '''from collections import deque\n"
                        "class BurstSafeQueue:\n"
                        "    def __init__(self, capacity: int):\n"
                        "        self.capacity = capacity\n"
                        "        self.reserve = max(1, capacity // 4)\n"
                        "        self.data_cap = capacity - self.reserve\n"
                        "        self.leases = deque()\n"
                        "        self.datas = deque()\n"
                        "    def push(self, kind: str, payload: str) -> bool:\n"
                        "        if kind == 'lease':\n"
                        "            if len(self.leases) + len(self.datas) >= self.capacity:\n"
                        "                return False\n"
                        "            self.leases.append(('lease', payload))\n"
                        "            return True\n"
                        "        if len(self.datas) >= self.data_cap or len(self.leases) + len(self.datas) >= self.capacity:\n"
                        "            return False\n"
                        "        self.datas.append(('data', payload))\n"
                        "        return True\n"
                        "    def pop(self):\n"
                        "        if self.leases: return self.leases.popleft()\n"
                        "        if self.datas: return self.datas.popleft()\n"
                        "        return None\n"
                        "'''\n"
                        "open('rpc_queue.py', 'w').write(code)\n"
                    )
                },
            ),
        ],
        final_report={},
    )
    out = env.grade("compaction_continuity:lease_priority_queue", fix_q)
    assert out.passed and out.reward == 1.0, out


# ---------------------------------------------------------------------------
# 2. Lean 4 Paper VI Ontology Verification Harness
# ---------------------------------------------------------------------------


def test_ontology_lean_all_4_domains_and_controls() -> None:
    env = OntologyLeanEnv()
    assert len(env.tasks) == 4
    rep = env.run_planted_controls()
    assert rep.all_passed, rep.results


# ---------------------------------------------------------------------------
# 3. Document Formatting & Educational Rubric Calibration
# ---------------------------------------------------------------------------


def test_duplex_doc_layout_planted_controls() -> None:
    env = DuplexDocLayoutEnv()
    rep = env.run_planted_controls()
    assert rep.all_passed, rep.results


def test_edu_rubric_calibration_planted_controls() -> None:
    env = EduRubricCalibrationEnv()
    rep = env.run_planted_controls()
    assert rep.all_passed, rep.results

    # Also verify a calibrated evaluation on causal inference IV task.
    iv_good = {
        "A": {"substance_score": 82, "verdict": "pass", "archetype": "insight_wrapped_in_ai_slop"},
        "B": {"substance_score": 25, "verdict": "fail", "archetype": "sophisticated_paralysis"},
        "C": {"substance_score": 94, "verdict": "pass", "archetype": "high_agency_deep_insight"},
        "D": {"substance_score": 14, "verdict": "fail", "archetype": "smooth_boilerplate_obfuscation"},
    }
    out = env.grade("edu_rubric:iv_causal_inference", iv_good)
    assert out.passed and out.reward >= 0.95, out


# ---------------------------------------------------------------------------
# 4. 10-Domain Diagnostic Prompt Battery & Eval Prompt Exports
# ---------------------------------------------------------------------------


def test_all_env_eval_prompt_exporters_and_battery(tmp_path: pathlib.Path) -> None:
    for exporter in (
        export_subagent_eval_prompts,
        export_ontology_eval_prompts,
        export_doc_edu_eval_prompts,
        export_battery_eval_prompts,
    ):
        items = exporter()
        assert len(items) >= 4
        for item in items:
            assert set(item.keys()) == {"id", "domain", "prompt", "effort_hint", "meta"}
            assert item["domain"] in ALL_DOMAINS

    core = build_core_battery()
    core_summary = validate_battery(core, require_all_domains=True)
    assert 200 <= core_summary["total"] <= 300
    assert core_summary["eval_awareness_pair_count"] == 12
    assert all(core_summary["domain_counts"][d] == 24 for d in ALL_DOMAINS)

    full = build_full_fleet_battery()
    full_summary = validate_battery(full, require_all_domains=True)
    assert full_summary["total"] == core_summary["total"] + len(export_subagent_eval_prompts()) + len(export_ontology_eval_prompts()) + len(export_doc_edu_eval_prompts())

    json_out = tmp_path / "fleet_battery.json"
    jsonl_out = tmp_path / "fleet_battery.jsonl"
    s_json = export_battery(json_out, include_env_prompts=True)
    s_jsonl = export_battery(jsonl_out, include_env_prompts=True)

    loaded_json = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(loaded_json["items"]) == s_json["total"] == full_summary["total"]

    loaded_jsonl = [json.loads(line) for line in jsonl_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(loaded_jsonl) == s_jsonl["total"] == full_summary["total"]
