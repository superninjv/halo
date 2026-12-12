"""Persistent RLHT session store and Hindsight-SDPO / circuit-pair dataset exporter.

Zero GPU dependencies — safe to import on CPU trainers, eval scripts, or web servers.
Every session file is written atomically (write temp + os.replace) so interrupted edits
never corrupt saved human-teacher targets.
"""

from __future__ import annotations

import json
import os
import pathlib
import time
import uuid
from typing import Any

from . import (
    DEFAULT_EFFORT,
    RLHT_CIRCUIT_PAIR_SCHEMA,
    RLHT_SESSION_SCHEMA,
    RLHT_TARGET_SCHEMA,
)

# Instruction appended ONLY to the privileged teacher prompt during Hindsight-SDPO
# self-correction so the student prompt stays completely un-hinted.
DEFAULT_RETRY_CLEAN_INSTRUCTION = (
    "You just discussed and corrected what went wrong in your earlier answer to the "
    "original question above. Now answer the ORIGINAL first user question directly from "
    "scratch, incorporating those insights cleanly in your own voice. Do not apologize, "
    "do not mention the earlier mistake or conversation, and avoid stock boilerplate openers."
)


def utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic_write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def compute_circuit_delta(
    bad_probe: dict[str, Any] | None,
    good_probe: dict[str, Any] | None,
    top_n: int = 12,
) -> dict[str, Any]:
    """Compute compact (good - bad) deltas on 6-axis scores and tracked/top experts."""
    if not bad_probe or not good_probe:
        return {}
    bad_ax = bad_probe.get("answer_axes") or bad_probe.get("axes") or {}
    good_ax = good_probe.get("answer_axes") or good_probe.get("axes") or {}
    axis_delta: dict[str, dict[str, float]] = {}
    for ax in sorted(set(bad_ax) & set(good_ax)):
        b_row, g_row = bad_ax[ax], good_ax[ax]
        if isinstance(b_row, dict) and isinstance(g_row, dict):
            axis_delta[ax] = {
                band: round(float(g_row[band]) - float(b_row[band]), 4)
                for band in sorted(set(b_row) & set(g_row))
            }

    bad_key = bad_probe.get("key_exps") or {}
    good_key = good_probe.get("key_exps") or {}
    key_exp_delta = {
        k: round(float(good_key[k]) - float(bad_key[k]), 4)
        for k in sorted(set(bad_key) & set(good_key))
    }

    # Sparse per-expert mass map (top 40 stored per probe) -> top movers up/down.
    bad_sparse = bad_probe.get("top_mass_map") or {}
    good_sparse = good_probe.get("top_mass_map") or {}
    diffs: list[tuple[float, str, str, float, float]] = []
    for eid in set(bad_sparse) | set(good_sparse):
        b_ent = bad_sparse.get(eid)
        g_ent = good_sparse.get(eid)
        b_m = float(b_ent["mass"]) if b_ent else 0.0
        g_m = float(g_ent["mass"]) if g_ent else 0.0
        role = (g_ent or b_ent).get("role", "unknown")
        diffs.append((g_m - b_m, eid, role, b_m, g_m))
    diffs.sort(key=lambda row: row[0])
    top_down = [
        {"id": eid, "role": role, "bad": round(bm, 4), "good": round(gm, 4), "delta": round(dm, 4)}
        for dm, eid, role, bm, gm in diffs[:top_n]
        if dm < -1e-4
    ]
    top_up = [
        {"id": eid, "role": role, "bad": round(bm, 4), "good": round(gm, 4), "delta": round(dm, 4)}
        for dm, eid, role, bm, gm in diffs[-top_n:][::-1]
        if dm > 1e-4
    ]
    return {
        "axis_delta_good_minus_bad": axis_delta,
        "key_exp_delta_good_minus_bad": key_exp_delta,
        "top_experts_down": top_down,
        "top_experts_up": top_up,
    }


def build_hindsight_teacher_messages(
    session: dict[str, Any],
    up_to_turn_idx: int | None = None,
    instruction: str = DEFAULT_RETRY_CLEAN_INSTRUCTION,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Build matched (student_messages, teacher_messages) for Hindsight-SDPO.

    student_messages holds ONLY the clean initial prompt (optional system prompt + first user
    message) with zero hints. teacher_messages holds the full investigation/correction dialogue
    up to `up_to_turn_idx` followed by `instruction` asking for a clean answer to turn 0.
    """
    turns = session.get("turns") or []
    sys_prompt = (session.get("system_prompt") or "").strip()
    end = len(turns) if up_to_turn_idx is None else min(len(turns), up_to_turn_idx + 1)

    first_user: dict[str, Any] | None = None
    for t in turns[:end]:
        if t.get("role") == "user":
            first_user = t
            break
    if first_user is None:
        raise ValueError("Session has no user turn to build student/teacher messages from.")

    student_msgs: list[dict[str, str]] = []
    teacher_msgs: list[dict[str, str]] = []
    if sys_prompt:
        student_msgs.append({"role": "system", "content": sys_prompt})
        teacher_msgs.append({"role": "system", "content": sys_prompt})

    student_msgs.append({"role": "user", "content": first_user["content"]})

    for t in turns[:end]:
        role = t.get("role")
        if role not in ("user", "assistant"):
            continue
        msg: dict[str, str] = {"role": role, "content": t.get("content", "")}
        if role == "assistant" and t.get("thinking"):
            msg["reasoning_content"] = t["thinking"]
        teacher_msgs.append(msg)

    teacher_msgs.append({"role": "user", "content": instruction})
    return student_msgs, teacher_msgs


def build_chat_messages(
    session: dict[str, Any],
    up_to_turn_idx: int | None = None,
    include_reasoning: bool = False,
) -> list[dict[str, str]]:
    """Build standard multi-turn chat messages for Inkling's chat_template."""
    turns = session.get("turns") or []
    end = len(turns) if up_to_turn_idx is None else min(len(turns), up_to_turn_idx + 1)
    msgs: list[dict[str, str]] = []
    sys_prompt = (session.get("system_prompt") or "").strip()
    if sys_prompt:
        msgs.append({"role": "system", "content": sys_prompt})
    for t in turns[:end]:
        role = t.get("role")
        if role not in ("user", "assistant"):
            continue
        msg: dict[str, str] = {"role": role, "content": t.get("content", "")}
        if include_reasoning and role == "assistant" and t.get("thinking"):
            msg["reasoning_content"] = t["thinking"]
        msgs.append(msg)
    return msgs


class RLHTStore:
    """Directory-backed JSON store for RLHT sessions + exported SDPO/circuit JSONL packs."""

    def __init__(self, data_dir: pathlib.Path | str) -> None:
        self.data_dir = pathlib.Path(data_dir).expanduser().resolve()
        self.sessions_dir = self.data_dir / "sessions"
        self.exports_dir = self.data_dir / "exports"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

    def _session_path(self, sid: str) -> pathlib.Path:
        safe = "".join(ch for ch in sid if ch.isalnum() or ch in ("-", "_"))
        if not safe or safe != sid:
            raise ValueError(f"Invalid session id: {sid!r}")
        return self.sessions_dir / f"{safe}.json"

    def create_session(
        self,
        title: str = "",
        system_prompt: str = "",
        effort: float = DEFAULT_EFFORT,
        steer_preset: str = "baseline",
        train_eligible: bool = True,
        domain_tag: str = "general",
    ) -> dict[str, Any]:
        sid = f"rlht_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{uuid.uuid4().hex[:6]}"
        now = utc_now_iso()
        sess: dict[str, Any] = {
            "schema": RLHT_SESSION_SCHEMA,
            "id": sid,
            "title": title.strip() or "New RLHT Session",
            "domain_tag": domain_tag.strip() or "general",
            "train_eligible": bool(train_eligible),
            "system_prompt": system_prompt,
            "default_effort": float(effort),
            "default_steer": steer_preset,
            "created_at": now,
            "updated_at": now,
            "notes": "",
            "turns": [],
            "targets": [],
        }
        self.save_session(sess)
        return sess

    def load_session(self, sid: str) -> dict[str, Any]:
        p = self._session_path(sid)
        if not p.exists():
            raise FileNotFoundError(f"Session not found: {sid}")
        return json.loads(p.read_text(encoding="utf-8"))

    def save_session(self, sess: dict[str, Any]) -> None:
        sess["updated_at"] = utc_now_iso()
        atomic_write_json(self._session_path(sess["id"]), sess)

    def list_sessions(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.sessions_dir.glob("*.json"), reverse=True):
            try:
                s = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            targets = s.get("targets") or []
            out.append(
                {
                    "id": s["id"],
                    "title": s.get("title") or s["id"],
                    "domain_tag": s.get("domain_tag", "general"),
                    "train_eligible": bool(s.get("train_eligible", True)),
                    "turn_count": len(s.get("turns") or []),
                    "target_count": len(targets),
                    "sdpo_count": sum(1 for t in targets if t.get("target_kind") == "self_correction_sdpo"),
                    "gold_count": sum(1 for t in targets if t.get("target_kind") == "human_gold_edit"),
                    "hold_firm_count": sum(1 for t in targets if t.get("target_kind") == "hold_firm_pushback"),
                    "updated_at": s.get("updated_at", ""),
                }
            )
        out.sort(key=lambda r: r["updated_at"], reverse=True)
        return out

    def global_counts(self) -> dict[str, int]:
        counts = {
            "sessions": 0,
            "train_eligible_sessions": 0,
            "targets_total": 0,
            "self_correction_sdpo": 0,
            "human_gold_edit": 0,
            "hold_firm_pushback": 0,
            "good_exemplar": 0,
            "aspect_critique": 0,
            "circuit_pairs": 0,
        }
        for p in self.sessions_dir.glob("*.json"):
            try:
                s = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            counts["sessions"] += 1
            if s.get("train_eligible", True):
                counts["train_eligible_sessions"] += 1
            for t in s.get("targets") or []:
                counts["targets_total"] += 1
                kind = t.get("target_kind", "")
                if kind in counts:
                    counts[kind] += 1
                if t.get("y_bad_text") and t.get("y_fixed_text"):
                    counts["circuit_pairs"] += 1
        return counts

    def export_training_pack(self) -> dict[str, Any]:
        """Export all train_eligible RLHT targets to SDPO JSONL and circuit-pair JSONL."""
        sdpo_rows: list[dict[str, Any]] = []
        pair_rows: list[dict[str, Any]] = []

        for p in sorted(self.sessions_dir.glob("*.json")):
            sess = json.loads(p.read_text(encoding="utf-8"))
            if not sess.get("train_eligible", True):
                continue
            for tgt in sess.get("targets") or []:
                row = {
                    "schema": RLHT_TARGET_SCHEMA,
                    "target_id": tgt["id"],
                    "session_id": sess["id"],
                    "domain_tag": sess.get("domain_tag", "general"),
                    "target_kind": tgt["target_kind"],
                    "effort": tgt.get("effort", sess.get("default_effort", DEFAULT_EFFORT)),
                    "student_prompt_messages": tgt.get("student_prompt_messages") or [],
                    "teacher_prompt_messages": tgt.get("teacher_prompt_messages") or [],
                    "y_fixed_think": tgt.get("y_fixed_think", ""),
                    "y_fixed_text": tgt.get("y_fixed_text", ""),
                    "y_bad_think": tgt.get("y_bad_think", ""),
                    "y_bad_text": tgt.get("y_bad_text", ""),
                    "teacher_note": tgt.get("teacher_note", ""),
                    "human_comment": tgt.get("human_comment", tgt.get("teacher_note", "")),
                    "aspect_scores": tgt.get("aspect_scores") or {},
                    "expert_policy": tgt.get("expert_policy", "all_non_harm"),
                    "penalize_experts": list(tgt.get("penalize_experts") or []),
                    "protect_experts": list(tgt.get("protect_experts") or []),
                    "steer_preset": tgt.get("steer_preset", "baseline"),
                    "circuit_delta": tgt.get("circuit_delta") or {},
                    "created_at": tgt.get("created_at", ""),
                }
                sdpo_rows.append(row)

                if row["y_bad_text"] and row["y_fixed_text"]:
                    user_prompt = ""
                    for m in row["student_prompt_messages"]:
                        if m.get("role") == "user":
                            user_prompt = m.get("content", "")
                    pair_rows.append(
                        {
                            "schema": RLHT_CIRCUIT_PAIR_SCHEMA,
                            "pair_id": tgt["id"],
                            "session_id": sess["id"],
                            "domain_tag": row["domain_tag"],
                            "target_kind": row["target_kind"],
                            "user": user_prompt,
                            "pos": row["y_fixed_text"],
                            "neg": row["y_bad_text"],
                            "teacher_note": row["teacher_note"],
                            "circuit_delta": row["circuit_delta"],
                        }
                    )

        sdpo_path = self.exports_dir / "rlht_sdpo_targets.jsonl"
        pair_path = self.exports_dir / "rlht_circuit_pairs.jsonl"
        for out_path, rows in ((sdpo_path, sdpo_rows), (pair_path, pair_rows)):
            tmp = out_path.with_suffix(f".jsonl.tmp.{os.getpid()}")
            with tmp.open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, out_path)

        return {
            "sdpo_path": str(sdpo_path),
            "sdpo_count": len(sdpo_rows),
            "circuit_pairs_path": str(pair_path),
            "circuit_pairs_count": len(pair_rows),
            "exported_at": utc_now_iso(),
        }
