#!/usr/bin/env python3
"""Local HTTP server for the RLHT (Reinforcement Learning with Human Teacher) Interactive Studio.

All model paths, port, and data directory are configured via CLI flags or RLHT_* environment
variables (zero hardcoded machine paths).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from . import (
    DEFAULT_DSPARK_K,
    DEFAULT_EFFORT,
    DEFAULT_HOST,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_PORT,
    DEFAULT_VRAM_HARD_CAP_GB,
)
from .dataset_export import (
    DEFAULT_RETRY_CLEAN_INSTRUCTION,
    RLHTStore,
    build_chat_messages,
    build_hindsight_teacher_messages,
    compute_circuit_delta,
    utc_now_iso,
)
from .engine_worker import Box12RLHTEngine
from .expert_policy import POLICY_SPECS, parse_expert_id, suggest_expert_policy

UI_HTML_PATH = pathlib.Path(__file__).resolve().parent / "studio_ui.html"


def _find_turn(sess: dict[str, Any], turn_id: str) -> tuple[int, dict[str, Any]]:
    for idx, t in enumerate(sess.get("turns") or []):
        if t.get("id") == turn_id:
            return idx, t
    raise KeyError(f"Turn not found: {turn_id}")


def _find_latest_bad_turn(sess: dict[str, Any], up_to: int | None = None) -> tuple[int | None, dict[str, Any] | None]:
    turns = sess.get("turns") or []
    limit = len(turns) if up_to is None else min(len(turns), up_to + 1)
    # Prefer the latest explicitly marked 'bad' assistant turn; fall back to the first assistant turn.
    for idx in range(limit - 1, -1, -1):
        t = turns[idx]
        if t.get("role") == "assistant" and t.get("tag") == "bad":
            return idx, t
    for idx in range(limit):
        t = turns[idx]
        if t.get("role") == "assistant":
            return idx, t
    return None, None


class RLHTApp:
    """Application controller tying RLHTStore and Box12RLHTEngine together."""

    def __init__(self, store: RLHTStore, engine: Box12RLHTEngine) -> None:
        self.store = store
        self.engine = engine

    def get_status(self) -> dict[str, Any]:
        return {
            "engine": self.engine.status(),
            "data_dir": str(self.store.data_dir),
            "counts": self.store.global_counts(),
            "sessions": self.store.list_sessions(),
            "default_retry_instruction": DEFAULT_RETRY_CLEAN_INSTRUCTION,
            "expert_policies": {
                k: {"label": v["label"], "description": v["description"], "freeze_shared": v["freeze_shared"]}
                for k, v in POLICY_SPECS.items()
            },
        }

    def create_session(self, body: dict[str, Any]) -> dict[str, Any]:
        sess = self.store.create_session(
            title=str(body.get("title") or ""),
            system_prompt=str(body.get("system_prompt") or ""),
            effort=float(body.get("effort", DEFAULT_EFFORT)),
            steer_preset=str(body.get("steer_preset") or "baseline"),
            train_eligible=bool(body.get("train_eligible", True)),
            domain_tag=str(body.get("domain_tag") or "general"),
        )
        return {"session": sess, "sessions": self.store.list_sessions(), "counts": self.store.global_counts()}

    def update_meta(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        sess = self.store.load_session(sid)
        for field in ("title", "domain_tag", "system_prompt", "notes", "default_steer"):
            if field in body and body[field] is not None:
                sess[field] = str(body[field])
        if "train_eligible" in body:
            sess["train_eligible"] = bool(body["train_eligible"])
        if "default_effort" in body:
            sess["default_effort"] = float(body["default_effort"])
        self.store.save_session(sess)
        return {"session": sess, "sessions": self.store.list_sessions(), "counts": self.store.global_counts()}

    def chat(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        user_text = str(body.get("content") or "").strip()
        if not user_text:
            raise ValueError("Empty user message.")
        sess = self.store.load_session(sid)
        effort = float(body.get("effort", sess.get("default_effort", DEFAULT_EFFORT)))
        temperature = float(body.get("temperature", 0.0))
        max_new = int(body.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
        steer = str(body.get("steer_preset") or sess.get("default_steer") or "baseline")
        include_reasoning = bool(body.get("include_reasoning", False))

        user_turn = {
            "id": f"u_{uuid.uuid4().hex[:8]}",
            "role": "user",
            "content": user_text,
            "kind": str(body.get("user_kind") or "normal"),
            "created_at": utc_now_iso(),
        }
        sess["turns"].append(user_turn)
        if len(sess["turns"]) == 1 and sess.get("title", "").startswith("New RLHT"):
            sess["title"] = user_text.splitlines()[0][:64]
        self.store.save_session(sess)

        msgs = build_chat_messages(sess, include_reasoning=include_reasoning)
        gen = self.engine.generate_turn(
            msgs,
            effort=effort,
            max_new_tokens=max_new,
            temperature=temperature,
            steer_preset=steer,
        )
        asst_turn = {
            "id": f"a_{uuid.uuid4().hex[:8]}",
            "role": "assistant",
            "thinking": gen["thinking"],
            "content": gen["content"],
            "finish_reason": gen["finish_reason"],
            "gen_tokens": gen["gen_tokens"],
            "tok_per_s": gen["tok_per_s"],
            "wall_s": gen["wall_s"],
            "effort": gen["effort"],
            "temperature": gen["temperature"],
            "steer_preset": gen["steer_preset"],
            "probe": gen["probe"],
            "tag": "",
            "note": "",
            "comparisons": [],
            "created_at": utc_now_iso(),
        }
        sess["turns"].append(asst_turn)
        self.store.save_session(sess)
        return {
            "session": sess,
            "turn": asst_turn,
            "sessions": self.store.list_sessions(),
            "counts": self.store.global_counts(),
            "engine": self.engine.status(),
        }

    def critique_turn(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        """Save nuanced per-aspect ratings (1-5), free-text critique, and expert-targeting policy on a turn."""
        sess = self.store.load_session(sid)
        turn_id = str(body.get("turn_id") or "")
        idx, turn = _find_turn(sess, turn_id)
        if turn.get("role") != "assistant":
            raise ValueError("Critiques attach to an assistant turn.")

        raw_aspects = body.get("aspects")
        aspects: dict[str, int | None] = dict(turn.get("aspects") or {})
        if isinstance(raw_aspects, dict):
            for key in ("content", "prose", "directness", "overall"):
                if key in raw_aspects:
                    val = raw_aspects[key]
                    if val is None or val == "":
                        aspects.pop(key, None)
                    else:
                        iv = int(val)
                        if not 1 <= iv <= 5:
                            raise ValueError(f"Aspect {key!r} must be 1..5, got {iv}")
                        aspects[key] = iv
        turn["aspects"] = aspects

        if "comment" in body and body["comment"] is not None:
            turn["comment"] = str(body["comment"])
            turn["note"] = turn["comment"]
        elif "note" in body and body["note"] is not None:
            turn["comment"] = str(body["note"])
            turn["note"] = turn["comment"]

        if "hold_firm" in body and body["hold_firm"] is not None:
            turn["hold_firm"] = bool(body["hold_firm"])

        if "penalize_experts" in body and body["penalize_experts"] is not None:
            turn["penalize_experts"] = [
                f"L{l:02d}.E{e:03d}" for l, e in (parse_expert_id(x) for x in body["penalize_experts"])
            ]
        if "protect_experts" in body and body["protect_experts"] is not None:
            turn["protect_experts"] = [
                f"L{l:02d}.E{e:03d}" for l, e in (parse_expert_id(x) for x in body["protect_experts"])
            ]

        req_policy = str(body.get("expert_policy") or turn.get("expert_policy") or "auto").strip()
        if req_policy not in POLICY_SPECS:
            raise ValueError(f"Unknown expert_policy: {req_policy!r}")
        turn["expert_policy"] = req_policy
        pen_list = list(turn.get("penalize_experts") or [])
        prot_list = list(turn.get("protect_experts") or [])
        resolved_policy = (
            suggest_expert_policy(aspects, penalize_experts=pen_list) if req_policy == "auto" else req_policy
        )
        turn["resolved_expert_policy"] = resolved_policy

        ov = aspects.get("overall")
        low_any = any(v is not None and v <= 2 for v in aspects.values())
        if turn.get("hold_firm"):
            turn["tag"] = "hold_firm"
        elif ov is not None and ov >= 4 and not low_any and not pen_list:
            turn["tag"] = "good"
        elif low_any or pen_list:
            turn["tag"] = "bad"
        elif aspects or (turn.get("comment") or "").strip():
            turn["tag"] = "mixed"
        else:
            turn["tag"] = ""

        save_target = bool(body.get("save_target", False))
        comment_str = (turn.get("comment") or "").strip()
        prefix_msgs = build_chat_messages(sess, up_to_turn_idx=idx - 1) if idx > 0 else []
        target_kind: str | None = None
        if turn.get("hold_firm"):
            target_kind = "hold_firm_pushback"
        elif save_target or low_any or pen_list or (ov is not None and ov >= 4):
            if low_any or pen_list or (save_target and (ov is None or ov <= 3)):
                target_kind = "aspect_critique"
            elif ov is not None and ov >= 4:
                target_kind = "good_exemplar"

        if target_kind is not None:
            existing = next(
                (
                    t
                    for t in sess["targets"]
                    if t.get("source_turn_id") == turn_id
                    and t.get("target_kind") in ("aspect_critique", "good_exemplar", "hold_firm_pushback")
                ),
                None,
            )
            is_pos = target_kind in ("good_exemplar", "hold_firm_pushback")
            tgt_obj = {
                "id": existing["id"] if existing else f"tgt_{uuid.uuid4().hex[:8]}",
                "target_kind": target_kind,
                "source_turn_id": turn_id,
                "effort": turn.get("effort", sess.get("default_effort", DEFAULT_EFFORT)),
                "steer_preset": turn.get("steer_preset", "baseline"),
                "student_prompt_messages": prefix_msgs,
                "teacher_prompt_messages": prefix_msgs,
                "y_fixed_think": turn.get("thinking", "") if is_pos else "",
                "y_fixed_text": turn.get("content", "") if is_pos else "",
                "y_bad_think": "" if is_pos else turn.get("thinking", ""),
                "y_bad_text": "" if is_pos else turn.get("content", ""),
                "teacher_note": comment_str,
                "human_comment": comment_str,
                "aspect_scores": dict(aspects),
                "expert_policy": resolved_policy,
                "penalize_experts": pen_list,
                "protect_experts": prot_list,
                "circuit_delta": {},
                "created_at": utc_now_iso(),
            }
            if existing is not None:
                existing.update(tgt_obj)
            else:
                sess["targets"].append(tgt_obj)

        self.store.save_session(sess)
        return {"session": sess, "sessions": self.store.list_sessions(), "counts": self.store.global_counts()}

    def tag_turn(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        sess = self.store.load_session(sid)
        turn_id = str(body.get("turn_id") or "")
        tag = str(body.get("tag") or "")
        if tag not in ("", "bad", "good", "hold_firm", "mixed"):
            raise ValueError(f"Unsupported tag: {tag!r}")
        idx, turn = _find_turn(sess, turn_id)
        if turn.get("role") != "assistant":
            raise ValueError("Only assistant turns can be tagged.")

        turn["tag"] = tag
        if "note" in body and body["note"] is not None:
            turn["note"] = str(body["note"])
            turn["comment"] = turn["note"]
        if tag == "hold_firm":
            turn["hold_firm"] = True
        elif tag == "":
            turn["hold_firm"] = False

        # Automatically record positive / anti-sycophancy hold-firm turns as RLHT targets.
        if tag in ("good", "hold_firm"):
            target_kind = "hold_firm_pushback" if tag == "hold_firm" else "good_exemplar"
            prefix_msgs = build_chat_messages(sess, up_to_turn_idx=idx - 1) if idx > 0 else []
            existing = next(
                (t for t in sess["targets"] if t.get("source_turn_id") == turn_id and t.get("target_kind") == target_kind),
                None,
            )
            tgt_obj = {
                "id": existing["id"] if existing else f"tgt_{uuid.uuid4().hex[:8]}",
                "target_kind": target_kind,
                "source_turn_id": turn_id,
                "effort": turn.get("effort", sess.get("default_effort", DEFAULT_EFFORT)),
                "steer_preset": turn.get("steer_preset", "baseline"),
                "student_prompt_messages": prefix_msgs,
                "teacher_prompt_messages": prefix_msgs,
                "y_fixed_think": turn.get("thinking", ""),
                "y_fixed_text": turn.get("content", ""),
                "y_bad_think": "",
                "y_bad_text": "",
                "teacher_note": turn.get("note", ""),
                "circuit_delta": {},
                "created_at": utc_now_iso(),
            }
            if existing is not None:
                existing.update(tgt_obj)
            else:
                sess["targets"].append(tgt_obj)

        self.store.save_session(sess)
        return {"session": sess, "sessions": self.store.list_sessions(), "counts": self.store.global_counts()}

    def edit_gold(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        sess = self.store.load_session(sid)
        turn_id = str(body.get("turn_id") or "")
        gold_text = str(body.get("gold_text") or "").strip()
        teacher_note = str(body.get("teacher_note") or "").strip()
        anchor_first = bool(body.get("anchor_first_prompt", False))
        if not gold_text:
            raise ValueError("Gold reply text cannot be empty.")

        idx, turn = _find_turn(sess, turn_id)
        if turn.get("role") != "assistant":
            raise ValueError("Gold edits attach to an assistant turn.")

        if anchor_first:
            student_msgs, _ = build_hindsight_teacher_messages(sess, up_to_turn_idx=idx)
        else:
            student_msgs = build_chat_messages(sess, up_to_turn_idx=idx - 1) if idx > 0 else []

        effort = float(turn.get("effort", sess.get("default_effort", DEFAULT_EFFORT)))
        gold_probe = self.engine.probe_candidate_text(student_msgs, gold_text, effort=effort, steer_preset="baseline")
        delta = compute_circuit_delta(turn.get("probe"), gold_probe)

        turn["tag"] = turn.get("tag") or "bad"
        aspects = dict(turn.get("aspects") or {})
        pen_list = list(turn.get("penalize_experts") or [])
        prot_list = list(turn.get("protect_experts") or [])
        req_policy = str(body.get("expert_policy") or turn.get("expert_policy") or "auto")
        resolved_policy = (
            suggest_expert_policy(aspects, penalize_experts=pen_list) if req_policy == "auto" else req_policy
        )
        full_note = teacher_note or str(turn.get("comment") or "").strip()
        tgt_id = f"tgt_{uuid.uuid4().hex[:8]}"
        tgt = {
            "id": tgt_id,
            "target_kind": "human_gold_edit",
            "source_turn_id": turn_id,
            "effort": effort,
            "steer_preset": "human_teacher",
            "student_prompt_messages": student_msgs,
            "teacher_prompt_messages": student_msgs,
            "y_fixed_think": "",
            "y_fixed_text": gold_text,
            "y_bad_think": turn.get("thinking", ""),
            "y_bad_text": turn.get("content", ""),
            "teacher_note": full_note,
            "human_comment": full_note,
            "aspect_scores": aspects,
            "expert_policy": resolved_policy,
            "penalize_experts": pen_list,
            "protect_experts": prot_list,
            "gold_probe": gold_probe,
            "circuit_delta": delta,
            "created_at": utc_now_iso(),
        }
        sess["targets"].append(tgt)
        turn["gold_edit"] = {
            "target_id": tgt_id,
            "text": gold_text,
            "teacher_note": teacher_note,
            "probe": gold_probe,
            "circuit_delta": delta,
            "created_at": tgt["created_at"],
        }
        self.store.save_session(sess)
        return {
            "session": sess,
            "target": tgt,
            "sessions": self.store.list_sessions(),
            "counts": self.store.global_counts(),
            "engine": self.engine.status(),
        }

    def retry_clean(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        """Generate Inkling's own clean self-correction on turn 0 conditioned on Jack's dialogue."""
        sess = self.store.load_session(sid)
        bad_turn_id = str(body.get("bad_turn_id") or "")
        if bad_turn_id:
            _, bad_turn = _find_turn(sess, bad_turn_id)
        else:
            _, bad_turn = _find_latest_bad_turn(sess)

        instruction = str(body.get("instruction") or "").strip()
        if not instruction:
            parts = [DEFAULT_RETRY_CLEAN_INSTRUCTION]
            if bad_turn:
                asp = bad_turn.get("aspects") or {}
                comment = (bad_turn.get("comment") or bad_turn.get("note") or "").strip()
                if asp:
                    score_txt = ", ".join(f"{k}={v}/5" for k, v in asp.items() if v is not None)
                    if score_txt:
                        parts.append(f"Human teacher aspect ratings on the prior reply: {score_txt}.")
                    if asp.get("content") and int(asp["content"]) >= 4 and asp.get("prose") and int(asp["prose"]) <= 2:
                        parts.append(
                            "Keep the substantive reasoning and core content intact; fix ONLY the prose, formatting, and tone."
                        )
                if comment:
                    parts.append(f"Human teacher critique: {comment}")
            instruction = "\n".join(parts)
        effort = float(body.get("effort", sess.get("default_effort", DEFAULT_EFFORT)))
        temperature = float(body.get("temperature", 0.0))
        max_new = int(body.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
        steer = str(body.get("steer_preset") or "baseline")

        student_msgs, teacher_msgs = build_hindsight_teacher_messages(sess, instruction=instruction)
        gen = self.engine.generate_turn(
            teacher_msgs,
            effort=effort,
            max_new_tokens=max_new,
            temperature=temperature,
            steer_preset=steer,
        )
        # Re-probe y_fixed under the clean student prompt so the circuit delta is apples-to-apples!
        student_probe = (
            self.engine.probe_candidate_text(student_msgs, gen["content"], effort=effort, steer_preset="baseline")
            if gen["content"]
            else gen["probe"]
        )
        delta = compute_circuit_delta(bad_turn.get("probe") if bad_turn else None, student_probe)
        aspects = dict(bad_turn.get("aspects") or {}) if bad_turn else {}
        pen_list = list(bad_turn.get("penalize_experts") or []) if bad_turn else []
        prot_list = list(bad_turn.get("protect_experts") or []) if bad_turn else []
        req_policy = str((bad_turn.get("expert_policy") if bad_turn else "") or "auto")
        resolved_policy = (
            suggest_expert_policy(aspects, penalize_experts=pen_list) if req_policy == "auto" else req_policy
        )

        return {
            "preview": {
                "bad_turn_id": bad_turn["id"] if bad_turn else "",
                "y_bad_think": bad_turn.get("thinking", "") if bad_turn else "",
                "y_bad_text": bad_turn.get("content", "") if bad_turn else "",
                "student_prompt_messages": student_msgs,
                "teacher_prompt_messages": teacher_msgs,
                "y_fixed_think": gen["thinking"],
                "y_fixed_text": gen["content"],
                "finish_reason": gen["finish_reason"],
                "gen_tokens": gen["gen_tokens"],
                "tok_per_s": gen["tok_per_s"],
                "wall_s": gen["wall_s"],
                "effort": effort,
                "steer_preset": steer,
                "aspect_scores": aspects,
                "human_comment": (bad_turn.get("comment") or "").strip() if bad_turn else "",
                "expert_policy": resolved_policy,
                "penalize_experts": pen_list,
                "protect_experts": prot_list,
                "probe": student_probe,
                "circuit_delta": delta,
            },
            "engine": self.engine.status(),
        }

    def save_sdpo(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        sess = self.store.load_session(sid)
        preview = body.get("preview") or {}
        fixed_text = str(body.get("y_fixed_text") or preview.get("y_fixed_text") or "").strip()
        if not fixed_text:
            raise ValueError("y_fixed_text cannot be empty.")

        bad_turn_id = str(preview.get("bad_turn_id") or "")
        bad_turn = None
        if bad_turn_id:
            try:
                _, bad_turn = _find_turn(sess, bad_turn_id)
            except KeyError:
                bad_turn = None

        student_msgs = preview.get("student_prompt_messages") or []
        teacher_msgs = preview.get("teacher_prompt_messages") or []
        effort = float(preview.get("effort", sess.get("default_effort", DEFAULT_EFFORT)))
        probe = preview.get("probe")
        if fixed_text != str(preview.get("y_fixed_text") or "").strip() and student_msgs:
            probe = self.engine.probe_candidate_text(student_msgs, fixed_text, effort=effort, steer_preset="baseline")

        delta = compute_circuit_delta(bad_turn.get("probe") if bad_turn else None, probe)
        note_str = str(body.get("teacher_note") or preview.get("human_comment") or "").strip()
        tgt = {
            "id": f"tgt_{uuid.uuid4().hex[:8]}",
            "target_kind": "self_correction_sdpo",
            "source_turn_id": bad_turn_id,
            "effort": effort,
            "steer_preset": str(preview.get("steer_preset") or "baseline"),
            "student_prompt_messages": student_msgs,
            "teacher_prompt_messages": teacher_msgs,
            "y_fixed_think": str(preview.get("y_fixed_think") or ""),
            "y_fixed_text": fixed_text,
            "y_bad_think": str(preview.get("y_bad_think") or ""),
            "y_bad_text": str(preview.get("y_bad_text") or ""),
            "teacher_note": note_str,
            "human_comment": note_str,
            "aspect_scores": dict(preview.get("aspect_scores") or {}),
            "expert_policy": str(preview.get("expert_policy") or "all_non_harm"),
            "penalize_experts": list(preview.get("penalize_experts") or []),
            "protect_experts": list(preview.get("protect_experts") or []),
            "fixed_probe": probe,
            "circuit_delta": delta,
            "created_at": utc_now_iso(),
        }
        sess["targets"].append(tgt)
        self.store.save_session(sess)
        return {
            "session": sess,
            "target": tgt,
            "sessions": self.store.list_sessions(),
            "counts": self.store.global_counts(),
        }

    def compare_steer(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        sess = self.store.load_session(sid)
        turn_id = str(body.get("turn_id") or "")
        steer = str(body.get("steer_preset") or "loop_ko")
        idx, turn = _find_turn(sess, turn_id)
        if turn.get("role") != "assistant":
            raise ValueError("Compare SteerMoE attaches to an assistant turn.")
        prefix_msgs = build_chat_messages(sess, up_to_turn_idx=idx - 1) if idx > 0 else []
        effort = float(turn.get("effort", sess.get("default_effort", DEFAULT_EFFORT)))
        gen = self.engine.generate_turn(
            prefix_msgs,
            effort=effort,
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
            temperature=0.0,
            steer_preset=steer,
        )
        delta = compute_circuit_delta(turn.get("probe"), gen["probe"])
        comp = {
            "id": f"cmp_{uuid.uuid4().hex[:6]}",
            "steer_preset": steer,
            "thinking": gen["thinking"],
            "content": gen["content"],
            "finish_reason": gen["finish_reason"],
            "tok_per_s": gen["tok_per_s"],
            "probe": gen["probe"],
            "circuit_delta": delta,
            "created_at": utc_now_iso(),
        }
        turn.setdefault("comparisons", []).append(comp)
        self.store.save_session(sess)
        return {"session": sess, "comparison": comp, "engine": self.engine.status()}

    def delete_target(self, sid: str, target_id: str) -> dict[str, Any]:
        sess = self.store.load_session(sid)
        sess["targets"] = [t for t in (sess.get("targets") or []) if t.get("id") != target_id]
        self.store.save_session(sess)
        return {"session": sess, "sessions": self.store.list_sessions(), "counts": self.store.global_counts()}

    def export_pack(self) -> dict[str, Any]:
        res = self.store.export_training_pack()
        res["counts"] = self.store.global_counts()
        return res


def make_handler(app: RLHTApp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[rlht-studio] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path in ("/", "/index.html"):
                    html = UI_HTML_PATH.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return
                if path == "/api/status":
                    self._send_json(HTTPStatus.OK, app.get_status())
                    return
                if path.startswith("/api/sessions/"):
                    sid = path.split("/")[3]
                    sess = app.store.load_session(sid)
                    self._send_json(HTTPStatus.OK, {"session": sess})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})
            except Exception as exc:
                traceback.print_exc()
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            try:
                body = self._read_json()
                if parts == ["api", "sessions"]:
                    self._send_json(HTTPStatus.OK, app.create_session(body))
                    return
                if parts == ["api", "export"]:
                    self._send_json(HTTPStatus.OK, app.export_pack())
                    return
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "sessions":
                    sid, action = parts[2], parts[3]
                    if action == "meta":
                        self._send_json(HTTPStatus.OK, app.update_meta(sid, body))
                        return
                    if action == "chat":
                        self._send_json(HTTPStatus.OK, app.chat(sid, body))
                        return
                    if action == "tag":
                        self._send_json(HTTPStatus.OK, app.tag_turn(sid, body))
                        return
                    if action == "critique":
                        self._send_json(HTTPStatus.OK, app.critique_turn(sid, body))
                        return
                    if action == "edit_gold":
                        self._send_json(HTTPStatus.OK, app.edit_gold(sid, body))
                        return
                    if action == "retry_clean":
                        self._send_json(HTTPStatus.OK, app.retry_clean(sid, body))
                        return
                    if action == "save_sdpo":
                        self._send_json(HTTPStatus.OK, app.save_sdpo(sid, body))
                        return
                    if action == "compare_steer":
                        self._send_json(HTTPStatus.OK, app.compare_steer(sid, body))
                        return
                    if action == "delete_target":
                        self._send_json(HTTPStatus.OK, app.delete_target(sid, str(body.get("target_id") or "")))
                        return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST path: {parsed.path}"})
            except Exception as exc:
                traceback.print_exc()
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="RLHT Local Interactive Studio Server")
    ap.add_argument("--host", default=os.environ.get("RLHT_HOST", DEFAULT_HOST))
    ap.add_argument("--port", type=int, default=int(os.environ.get("RLHT_PORT", str(DEFAULT_PORT))))
    ap.add_argument("--base-dir", default=os.environ.get("RLHT_BASE_DIR", ""))
    ap.add_argument("--ckpt-dir", default=os.environ.get("RLHT_CKPT_DIR", ""))
    ap.add_argument("--tq-signs", default=os.environ.get("RLHT_TQ_SIGNS", ""))
    ap.add_argument("--sglang-trellis-dir", default=os.environ.get("RLHT_SGLANG_TRELLIS_DIR", ""))
    ap.add_argument("--atlas-path", default=os.environ.get("RLHT_ATLAS_PATH", ""))
    ap.add_argument(
        "--probe-dir",
        action="append",
        default=[],
        help="Path to a 48x2304 behavioral directions .pt file (repeatable; or colon-separated RLHT_PROBE_DIRS).",
    )
    ap.add_argument("--data-dir", default=os.environ.get("RLHT_DATA_DIR", "./rlht_sessions"))
    ap.add_argument("--max-seq-len", type=int, default=int(os.environ.get("RLHT_MAX_SEQ_LEN", str(DEFAULT_MAX_SEQ_LEN))))
    ap.add_argument("--vram-cap-gb", type=float, default=float(os.environ.get("RLHT_VRAM_CAP_GB", str(DEFAULT_VRAM_HARD_CAP_GB))))
    ap.add_argument("--dspark-k", type=int, default=int(os.environ.get("RLHT_DSPARK_K", str(DEFAULT_DSPARK_K))))
    ap.add_argument("--mock", action="store_true", help="Run without GPU for fast UI/store smoke testing.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    probe_paths: list[pathlib.Path] = [pathlib.Path(p) for p in args.probe_dir if p]
    env_probes = os.environ.get("RLHT_PROBE_DIRS", "")
    if env_probes:
        for chunk in env_probes.split(":"):
            if chunk.strip():
                probe_paths.append(pathlib.Path(chunk.strip()))

    if not args.mock:
        for req_name, req_val in (("base-dir", args.base_dir), ("ckpt-dir", args.ckpt_dir), ("tq-signs", args.tq_signs)):
            if not req_val:
                raise SystemExit(f"Missing required --{req_name} (or RLHT_{req_name.upper().replace('-', '_')}) unless --mock is set.")

    store = RLHTStore(args.data_dir)
    engine = Box12RLHTEngine(
        base_dir=pathlib.Path(args.base_dir or "."),
        ckpt_dir=pathlib.Path(args.ckpt_dir or "."),
        tq_signs_path=pathlib.Path(args.tq_signs or "."),
        sglang_trellis_dir=pathlib.Path(args.sglang_trellis_dir) if args.sglang_trellis_dir else None,
        atlas_path=pathlib.Path(args.atlas_path) if args.atlas_path else None,
        probe_dir_paths=probe_paths,
        max_seq_len=args.max_seq_len,
        vram_cap_gb=args.vram_cap_gb,
        dspark_k=args.dspark_k,
        mock_mode=args.mock,
    )
    app = RLHTApp(store, engine)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    st = engine.status()
    print(
        f"[rlht-studio] Listening on http://{args.host}:{args.port} | "
        f"ckpt={st.get('ckpt_name')} mock={st.get('mock_mode')} "
        f"vram={st.get('vram_used_gb')}/{st.get('vram_cap_gb')} GB "
        f"axes={len(st.get('loaded_axes') or [])} data={store.data_dir}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
