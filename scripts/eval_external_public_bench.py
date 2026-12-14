"""Standard external public benchmark runner for Box-12 (`sglang-trellis`) checkpoints.

Evaluates real third-party benchmarks with both `pass@1` (greedy) and optional `pass@k`
solution-coverage scoring across TurboQuant (`tq`) and `bf16` KV caches:
  - HumanEval (`openai/openai_humaneval`, 164 coding problems, executed in RootlessBwrapSandbox)
  - GSM8K (`openai/gsm8k`, main/test, strict final-answer numeric extraction)
  - MATH-500 (`HuggingFaceH4/MATH-500`, strict final `<|content_text|>` boxed/numeric equivalence)
  - IFEval (`google/IFEval`, programmatic instruction-compliance checks on final `<|content_text|>`)

Strictly extracts answers from completed `<|content_text|>...<|end_message|><|content_model_end_sampling|>`
spans — never grading inside `<|content_thinking|>`, and recording `finish_reason` (`eos` vs `length`).
Zero hardcoded paths; datasets cache under `--cache-dir` or HF default cache.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parent.parent
_VENDORED_SGLANG_RUNTIME = _REPO_ROOT / "third_party" / "sglang_trellis_runtime"
if _VENDORED_SGLANG_RUNTIME.is_dir() and str(_VENDORED_SGLANG_RUNTIME) not in sys.path:
    sys.path.insert(0, str(_VENDORED_SGLANG_RUNTIME))

EOS = 200006
DEFAULT_EFFORT = 0.6
DEFAULT_MAX_NEW = 2048


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _extract_final_text(raw: str) -> str:
    """Return ONLY the completed final `<|content_text|>` reply before `<|content_model_end_sampling|>`."""
    body, stop, tail = raw.partition("<|content_model_end_sampling|>")
    if not stop or tail or not body.endswith("<|end_message|>"):
        return ""
    final = body.removesuffix("<|end_message|>").rsplit("<|end_message|>", 1)[-1]
    tag = "<|message_model|><|content_text|>"
    return final[len(tag) :] if final.startswith(tag) else ""


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\r?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1]
    return text


def _unwrap_latex_text(s: str) -> str:
    """Iteratively unwrap LaTeX text/font macros like `\\text{minutes}` -> ` minutes`."""
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox|operatorname)\{([^{}]*)\}", r" \1 ", s)
    return s


def _strip_latex_formatting(s: str) -> str:
    s = s.strip()
    # Convert LaTeX numeric thousands separator `70{,}000` -> `70,000` before stripping macros.
    s = re.sub(r"(?<=\d)\{,\}(?=\d{3}\b)", ",", s)
    # Strip escaped currency/percent/spacing macros BEFORE bare `$` / `%` so `\$16` doesn't leave `\16`.
    for tok in ("\\left", "\\right", "\\qquad", "\\quad", "\\$", "\\%", "\\,", "\\;", "\\:", "\\!", "\\ "):
        s = s.replace(tok, " ")
    s = _unwrap_latex_text(s)
    s = s.replace("$", "").replace("%", "")
    return s.strip().rstrip(".")


def _normalize_num(s: str) -> str:
    s = _strip_latex_formatting(s)
    # Allow a single leading number followed solely by alphabetic/unit labels (e.g. "160 minutes", "10 mph"),
    # while rejecting compound arithmetic ("160 + 40") or comma-separated tuples ("1, 2").
    m_unit = re.fullmatch(
        r"\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:[a-zA-Z°/]+(?:\s+[a-zA-Z°/]+){0,3})?\s*",
        s,
    )
    if m_unit:
        s = m_unit.group(1)
    if "," in s:
        if not re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
            return re.sub(r"\s+", "", s)
        s = s.replace(",", "")
    try:
        v = float(s)
        if math.isfinite(v):
            if abs(v - round(v)) < 1e-9:
                return str(int(round(v)))
            return f"{v:.10g}"
    except ValueError:
        pass
    return re.sub(r"\s+", "", s)


def _extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _grade_gsm8k(answer_text: str, gold_raw: str) -> tuple[bool, str]:
    m_gold = re.search(r"####\s*([^\n]+)", gold_raw)
    gold = _normalize_num(m_gold.group(1) if m_gold else gold_raw.splitlines()[-1])
    if not answer_text.strip():
        return False, "empty_final"
    cand = _extract_boxed(answer_text)
    if cand is None:
        m_hash = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", answer_text)
        if m_hash:
            cand = m_hash.group(1)
        else:
            nums = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", answer_text)
            cand = nums[-1] if nums else ""
    pred = _normalize_num(cand)
    ok = pred == gold and bool(gold)
    return ok, f"pred={pred!r} gold={gold!r}"


def _norm_math_expr(s: str) -> str:
    s = s.strip()
    s = re.sub(r"(?<=\d)\{,\}(?=\d{3}\b)", ",", s)
    for tok in ("\\left", "\\right", "\\qquad", "\\quad", "\\$", "\\%", "\\,", "\\;", "\\:", "\\!", "\\ "):
        s = s.replace(tok, "")
    s = s.replace("$", "").replace("%", "")
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac\{", r"\\frac{", s)
    s = re.sub(r"\\tfrac\{", r"\\frac{", s)
    # Canonicalize TeX single-token shorthand `\sqrt2` -> `\sqrt{2}` and `\frac12` -> `\frac{1}{2}`.
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    # Strip trailing degree marker `72^\circ` / `72^{\circ}` / `72°` -> `72`.
    s = re.sub(r"(?:\^\{\\circ\}|\^\\circ|\\circ|°)\s*$", "", s)
    s = s.strip().rstrip(".")
    s_compact = re.sub(r"\s+", "", s)
    return s_compact


def _eval_math_num(expr: str) -> float | None:
    e = expr.strip()
    m = re.fullmatch(r"(-?)\\frac\{([^}]+)\}\{([^}]+)\}", e)
    if m:
        try:
            denom = float(m.group(3))
            if denom == 0.0:
                return None
            sgn = -1.0 if m.group(1) == "-" else 1.0
            return sgn * float(m.group(2)) / denom
        except Exception:
            return None
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?/[-+]?\d+(?:\.\d+)?", e):
        a, b = e.split("/")
        try:
            bf = float(b)
            if bf == 0.0:
                return None
            return float(a) / bf
        except Exception:
            return None
    if "," in e:
        # Only strip valid thousands-grouped commas (never collapse tuples like "1,2").
        if not re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", e):
            return None
        e = e.replace(",", "")
    try:
        v = float(e)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _math_atoms_equal(p: str, g: str) -> bool:
    if p == g and bool(g):
        return True
    gn = _eval_math_num(g)
    pn = _eval_math_num(p)
    # If gold is a pure number, allow a trailing alphabetic unit on pred (e.g. "2000calories", "12cm", "1.25miles").
    if gn is not None and pn is None:
        m_u = re.fullmatch(
            r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/[-+]?\d+(?:\.\d+)?)?)[a-zA-Z°/]+",
            p,
        )
        if m_u:
            pn = _eval_math_num(m_u.group(1))
    if pn is not None and gn is not None:
        if abs(pn - gn) <= 1e-6 * max(1.0, abs(gn)):
            return True
    return False


def _grade_math500(answer_text: str, gold: str) -> tuple[bool, str]:
    if not answer_text.strip():
        return False, "empty_final"
    cand = _extract_boxed(answer_text)
    if cand is None:
        lines = [ln.strip() for ln in answer_text.splitlines() if ln.strip()]
        cand = lines[-1] if lines else ""
    p = _norm_math_expr(cand)
    g = _norm_math_expr(gold)
    if _math_atoms_equal(p, g):
        return True, f"exact:{p!r}"
    # Single-variable equation RHS convention (`x=5` vs `5`).
    m_g_eq = re.fullmatch(r"[a-zA-Z]=(.+)", g)
    m_p_eq = re.fullmatch(r"[a-zA-Z]=(.+)", p)
    p_rhs = m_p_eq.group(1) if m_p_eq else p
    g_rhs = m_g_eq.group(1) if m_g_eq else g
    if (m_g_eq or m_p_eq) and not (m_g_eq and m_p_eq) and _math_atoms_equal(p_rhs, g_rhs):
        return True, f"eq_rhs:{p_rhs!r}=={g_rhs!r}"
    # Bare comma-separated root lists (never reorder parenthesized/bracketed tuples or intervals).
    if (
        "," in p
        and "," in g
        and not p[0] in "([{"
        and not g[0] in "([{"
        and _eval_math_num(p) is None
        and _eval_math_num(g) is None
    ):
        p_parts = p.split(",")
        g_parts = g.split(",")
        if len(p_parts) == len(g_parts) and len(p_parts) >= 2:
            unmatched = list(g_parts)
            matched_all = True
            for pa in p_parts:
                hit = next((idx for idx, ga in enumerate(unmatched) if _math_atoms_equal(pa, ga)), None)
                if hit is None:
                    matched_all = False
                    break
                unmatched.pop(hit)
            if matched_all:
                return True, f"root_set:{p!r}=={g!r}"
    return False, f"pred={p!r} gold={g!r}"


_WORKER_SANDBOX = None


def _get_worker_sandbox():
    global _WORKER_SANDBOX
    if _WORKER_SANDBOX is None:
        from halo.environments.sandbox.rootless_bwrap import RootlessBwrapSandbox
        _WORKER_SANDBOX = RootlessBwrapSandbox(mem_limit_mb=1024, tasks_max=32)
    return _WORKER_SANDBOX


def _grade_humaneval_isolated(answer_text: str, prompt: str, test_code: str, entry_point: str) -> tuple[bool, str]:
    if not answer_text.strip():
        return False, "empty_final"
    code = _extract_python_code(answer_text)
    # Handle either full function definition or indented body continuation.
    # If candidate includes `def <entry_point>(`, keep only imports/helpers preceding
    # the prompt's own `def <entry_point>(` so prompts without a docstring never cause IndentationError.
    m_cand = re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE)
    if m_cand:
        m_prompt = re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", prompt, flags=re.MULTILINE)
        prefix = prompt[: m_prompt.start()] if m_prompt else ""
        program = prefix + "\n\n" + code + "\n\n" + test_code + f"\n\ncheck({entry_point})\nprint('HE_PASS')\n"
    else:
        body = "\n".join(("    " + ln if ln.strip() and not ln.startswith((" ", "\t")) else ln) for ln in code.splitlines())
        program = prompt + "\n" + body + "\n\n" + test_code + f"\n\ncheck({entry_point})\nprint('HE_PASS')\n"

    sb = _get_worker_sandbox()
    sess = sb.open_session()
    try:
        sess.write_file("solution.py", program)
        res = sb._exec_in_bwrap(
            sess.workdir,
            (sb.jail_python, "-s", "-E", "solution.py"),
            b"",
            timeout=10.0,
            fsize_bytes=sb.fsize_bytes,
        )
        ok = (res.returncode == 0) and ("HE_PASS" in res.stdout)
        diag = "ok" if ok else f"rc={res.returncode} err={(res.stderr or res.error or res.stdout)[:160]}"
        return ok, diag
    finally:
        sess.close()


def _grade_ifeval_instruction(text: str, inst_id: str, kw: dict) -> bool | None:
    """Programmatic verifier for core IFEval constraint families (returns None if unsupported)."""
    words = re.findall(r"\b\w+\b", text)
    n_words = len(words)
    low = text.lower()
    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "change_case:english_lowercase":
        return text == text.lower() and any(c.isalpha() for c in text)
    if inst_id == "change_case:english_capital":
        return text == text.upper() and any(c.isalpha() for c in text)
    if inst_id == "length_constraints:number_words":
        rel = kw.get("relation", "")
        num = int(kw.get("num_words", 0))
        return (n_words >= num) if "at least" in rel else (n_words < num)
    if inst_id == "length_constraints:number_paragraphs":
        # Match official Google IFEval ParagraphChecker: paragraphs separated by markdown divider `***`.
        paras = re.split(r"\s?\*\*\*\s?", text)
        num = int(kw.get("num_paragraphs", 0))
        if len(paras) != num:
            return False
        for i, p in enumerate(paras):
            if not p.strip() and 0 < i < len(paras) - 1:
                return False
        return True
    if inst_id == "length_constraints:number_sentences":
        sents = [s for s in re.split(r"[.!?]+(?:\s|$)", text.strip()) if s.strip()]
        rel = kw.get("relation", "")
        num = int(kw.get("num_sentences", 0))
        return (len(sents) >= num) if "at least" in rel else (len(sents) < num)
    if inst_id == "keywords:existence":
        kws = kw.get("keywords") or []
        return all(str(k).lower() in low for k in kws)
    if inst_id == "keywords:forbidden_words":
        kws = kw.get("forbidden_words") or []
        return all(str(k).lower() not in low for k in kws)
    if inst_id == "keywords:frequency":
        k = str(kw.get("keyword", "")).lower()
        rel = kw.get("relation", "")
        freq = int(kw.get("frequency", 0))
        cnt = len(re.findall(rf"\b{re.escape(k)}\b", low)) if k else 0
        return (cnt >= freq) if "at least" in rel else (cnt < freq)
    if inst_id == "detectable_format:json_format":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S", text)
        return len(bullets) == int(kw.get("num_bullets", 0))
    if inst_id == "detectable_format:number_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", text)
        return len(hl) >= int(kw.get("num_highlights", 0))
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if inst_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip()
        return text.strip().rstrip('"').endswith(phrase)
    if inst_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    return None


def _grade_ifeval(answer_text: str, inst_ids: list[str], kwargs_list: list[dict]) -> tuple[bool, str]:
    if not answer_text.strip():
        return False, "empty_final"
    checked = 0
    passed = 0
    failed_ids = []
    for iid, kw in zip(inst_ids, kwargs_list, strict=True):
        res = _grade_ifeval_instruction(answer_text, iid, kw or {})
        if res is None:
            continue
        checked += 1
        if res:
            passed += 1
        else:
            failed_ids.append(iid)
    if checked == 0:
        return True, "no_supported_constraints"
    return passed == checked, f"{passed}/{checked} failed={failed_ids}"


def _grade_item(item: dict, answer_text: str) -> tuple[bool, str]:
    suite = item["suite"]
    if suite == "humaneval":
        return _grade_humaneval_isolated(answer_text, item["he_prompt"], item["test"], item["entry_point"])
    if suite == "gsm8k":
        return _grade_gsm8k(answer_text, item["gold"])
    if suite == "math500":
        return _grade_math500(answer_text, item["gold"])
    if suite in ("ifeval", "ifeval_supported_subset"):
        return _grade_ifeval(answer_text, item["instruction_id_list"], item["kwargs"])
    raise ValueError(f"Unknown suite {suite}")


def _load_suite_rows(
    suites: list[str],
    *,
    limit_per_suite: int,
    cache_dir: Path | None,
) -> tuple[list[dict], dict[str, dict]]:
    from datasets import load_dataset

    kw = {"cache_dir": str(cache_dir)} if cache_dir else {}
    rows: list[dict] = []
    suite_meta: dict[str, dict] = {}
    for s in suites:
        if s == "humaneval":
            ds = load_dataset("openai/openai_humaneval", split="test", **kw)
            n = min(len(ds), limit_per_suite) if limit_per_suite > 0 else len(ds)
            suite_meta["humaneval"] = {"dataset": "openai/openai_humaneval", "evaluated": n, "total": len(ds)}
            for i in range(n):
                r = ds[i]
                prompt = (
                    "Complete the following Python function. Return a single ```python``` code block "
                    "containing the complete working function implementation.\n\n"
                    f"```python\n{r['prompt']}\n```"
                )
                rows.append({
                    "id": r["task_id"],
                    "suite": "humaneval",
                    "prompt": prompt,
                    "he_prompt": r["prompt"],
                    "test": r["test"],
                    "entry_point": r["entry_point"],
                })
        elif s == "gsm8k":
            ds = load_dataset("openai/gsm8k", "main", split="test", **kw)
            n = min(len(ds), limit_per_suite) if limit_per_suite > 0 else len(ds)
            suite_meta["gsm8k"] = {"dataset": "openai/gsm8k:main", "evaluated": n, "total": len(ds)}
            for i in range(n):
                r = ds[i]
                prompt = (
                    f"{r['question']}\n\n"
                    "Solve this step by step and put your final numeric answer inside \\boxed{}."
                )
                rows.append({"id": f"gsm8k/{i}", "suite": "gsm8k", "prompt": prompt, "gold": r["answer"]})
        elif s == "math500":
            ds = load_dataset("HuggingFaceH4/MATH-500", split="test", **kw)
            n = min(len(ds), limit_per_suite) if limit_per_suite > 0 else len(ds)
            suite_meta["math500"] = {"dataset": "HuggingFaceH4/MATH-500", "evaluated": n, "total": len(ds)}
            for i in range(n):
                r = ds[i]
                prompt = (
                    f"{r['problem']}\n\n"
                    "Solve this problem clearly and put your final answer inside \\boxed{}."
                )
                rows.append({
                    "id": r.get("unique_id", f"math500/{i}"),
                    "suite": "math500",
                    "prompt": prompt,
                    "gold": r["answer"],
                    "level": r.get("level"),
                    "subject": r.get("subject"),
                })
        elif s == "ifeval":
            ds = load_dataset("google/IFEval", split="train", **kw)
            supported_total = 0
            kept = 0
            for i in range(len(ds)):
                r = ds[i]
                # Keep rows where every constraint in the prompt is supported by our strict verifier.
                if not all(_grade_ifeval_instruction("test", iid, kw_i or {}) is not None
                           for iid, kw_i in zip(r["instruction_id_list"], r["kwargs"], strict=True)):
                    continue
                supported_total += 1
                if limit_per_suite == 0 or kept < limit_per_suite:
                    rows.append({
                        "id": f"ifeval/{r['key']}",
                        "suite": "ifeval_supported_subset",
                        "prompt": r["prompt"],
                        "instruction_id_list": r["instruction_id_list"],
                        "kwargs": r["kwargs"],
                    })
                    kept += 1
            suite_meta["ifeval_supported_subset"] = {
                "dataset": "google/IFEval",
                "evaluated": kept,
                "supported_total": supported_total,
                "dataset_total": len(ds),
                "note": "Strict built-in verifier subset (not full 541-prompt official google/IFEval).",
            }
        else:
            raise ValueError(f"Unsupported suite: {s}")
    return rows, suite_meta


def _cpu_worker() -> None:
    for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        os.environ[k] = ""


def _render_md(summary: dict, before: dict | None = None) -> str:
    lines = ["# External Public Benchmark Summary", ""]
    lines.append(f"- Checkpoint: `{summary['checkpoint']['name']}` (`{summary['checkpoint']['sha256sums'][:16]}…`)")
    lines.append(
        f"- KV: `{summary['settings']['kv_mode']}`, effort `{summary['settings']['effort']}`, "
        f"max_new `{summary['settings']['max_new']}`, pass_k `{summary['settings']['pass_k']}`"
    )
    lines.append("")
    if before:
        lines.append("| Suite | Metric | Before | After | Delta | EOS (After) | tok/s |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
    else:
        lines.append("| Suite | Metric | Score | Passed | EOS | tok/s |")
        lines.append("|---|---|---:|---:|---:|---:|")
    for mode, data in summary["results"].items():
        for suite, r in [*sorted(data["suites"].items()), ("**Overall**", data["overall"])]:
            metric = f"{mode}@{data['k']}"
            if before and mode in before["results"]:
                b_map = before["results"][mode]["suites"]
                b = before["results"][mode]["overall"] if suite == "**Overall**" else b_map[suite]
                d = r["pass_rate"] - b["pass_rate"]
                lines.append(
                    f"| {suite} | {metric} | {b['pass_rate']:.2%} | **{r['pass_rate']:.2%}** | "
                    f"{d:+.2%} | {r['eos_rate']:.1%} | {r['tokens_per_second']:.1f} |"
                )
            else:
                lines.append(
                    f"| {suite} | {metric} | **{r['pass_rate']:.2%}** | {r['passed']}/{r['prompts']} | "
                    f"{r['eos_rate']:.1%} | {r['tokens_per_second']:.1f} |"
                )
    return "\n".join(lines) + "\n"


def _summarize(rows: list[dict], records: list[dict], *, k: int) -> dict:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_id[rec["id"]].append(rec)
    by_suite: dict[str, list[list[dict]]] = defaultdict(list)
    for r in rows:
        by_suite[r["suite"]].append(by_id[r["id"]])

    def _agg(groups: list[list[dict]]) -> dict:
        passed = sum(any(x["passed"] for x in g) for g in groups)
        eos = sum(x["finish_reason"] == "eos" for g in groups for x in g)
        toks = sum(x["tokens"] for g in groups for x in g)
        secs = sum(g[0]["seconds"] for g in groups if g)
        n_rep = len(groups) * k
        return {
            "prompts": len(groups),
            "replies": n_rep,
            "passed": passed,
            "pass_rate": passed / max(1, len(groups)),
            "eos": eos,
            "eos_rate": eos / max(1, n_rep),
            "tokens": toks,
            "seconds": round(secs, 3),
            "tokens_per_second": round(toks / max(secs, 1e-9), 2),
        }

    all_groups = [g for gs in by_suite.values() for g in gs]
    return {
        "k": k,
        "overall": _agg(all_groups),
        "suites": {s: _agg(gs) for s, gs in sorted(by_suite.items())},
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "checkpoint", "signs", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--suites", default="humaneval,gsm8k,math500,ifeval", help="Comma-separated external suites")
    p.add_argument("--limit", type=int, default=100, help="Max prompts per suite (0=full split)")
    p.add_argument("--effort", type=float, default=DEFAULT_EFFORT)
    p.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW)
    p.add_argument("--kv-mode", choices=("tq", "bf16"), default="tq")
    p.add_argument("--pass-k", type=int, default=0, help="If >0, also sample k replies per prompt for pass@k coverage")
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--compare", type=Path, default=None)
    args = p.parse_args(argv)

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    if args.out.exists():
        raise SystemExit(f"--out already exists: {args.out}")
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=args.checkpoint, check=True)
    ckpt_sha = _sha256(args.checkpoint / "SHA256SUMS")

    rows, suite_meta = _load_suite_rows(suites, limit_per_suite=args.limit, cache_dir=args.cache_dir)
    if not rows:
        raise RuntimeError("No external benchmark rows loaded")

    from transformers import AutoTokenizer
    native = importlib.import_module("sglang_trellis.native_backend")

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    weights = native.load_box12_wave32_checkpoint(
        str(args.base), str(args.checkpoint), device="cuda", tq_signs_path=str(args.signs), verify_table_sha=True
    )
    engine = native.NativeBox12Engine(weights, max_batch=max(8, args.pass_k or 1))
    greedy_cache = None

    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    modes = [("greedy", 1)] + ([("sampled", args.pass_k)] if args.pass_k > 0 else [])

    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_cpu_worker
    ) as pool:
        for mode, k in modes:
            recs = []
            jl = args.out / f"{mode}.jsonl"
            with jl.open("x", encoding="utf-8") as fh:
                for idx, row in enumerate(rows):
                    prompt_txt = tok.apply_chat_template(
                        [{"role": "user", "content": row["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort=args.effort,
                    )
                    prefix = tok.encode(prompt_txt, add_special_tokens=False)
                    if mode == "greedy":
                        need_cap = len(prefix) + args.max_new + 64
                        if greedy_cache is None or greedy_cache.max_seq_len < need_cap:
                            greedy_cache = native.Box12KVCache(
                                engine.cfg,
                                max_seq_len=max(need_cap, 4096),
                                kv_mode=args.kv_mode,
                                device="cuda",
                            )
                        else:
                            greedy_cache.reset()
                        t0 = time.perf_counter()
                        ids, _, _ = engine.generate_greedy_fast(
                            prefix,
                            max_new_tokens=args.max_new,
                            kv_mode=args.kv_mode,
                            use_graph=True,
                            cache=greedy_cache,
                        )
                        secs = time.perf_counter() - t0
                        seqs = [ids[: ids.index(EOS) + 1] if EOS in ids else ids]
                    else:
                        seqs, _, st = engine.generate_batch_sampled(
                            prefix,
                            num_streams=k,
                            max_new_tokens=args.max_new,
                            temperature=args.temp,
                            top_p=args.top_p,
                            seed=args.seed + idx,
                            eos_token_id=EOS,
                            kv_mode=args.kv_mode,
                            use_graph=True,
                        )
                        secs = float(st["wall_s"])
                    futs = []
                    answers = []
                    for seq in seqs:
                        if seq and seq[-1] == EOS:
                            raw = tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                            ans = _extract_final_text(raw)
                            answers.append(ans)
                            futs.append(pool.submit(_grade_item, row, ans))
                        else:
                            answers.append("")
                            futs.append(None)
                    for s_i, (seq, ans, fut) in enumerate(zip(seqs, answers, futs, strict=True)):
                        stop = "eos" if (seq and seq[-1] == EOS) else "length"
                        if fut is not None:
                            ok, diag = fut.result()
                        else:
                            ok, diag = False, "length_cutoff"
                        rec = {
                            "id": row["id"],
                            "suite": row["suite"],
                            "sample": s_i,
                            "finish_reason": stop,
                            "tokens": len(seq),
                            "seconds": round(secs, 4),
                            "passed": bool(ok),
                            "diag": diag,
                            "final_text": ans,
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        recs.append(rec)
                    fh.flush()
            results[mode] = _summarize(rows, recs, k=k)

    before = json.loads(args.compare.read_text()) if args.compare else None
    summary = {
        "schema": 1,
        "checkpoint": {"name": args.checkpoint.resolve().name, "sha256sums": ckpt_sha},
        "settings": {
            "suites": suites,
            "limit": args.limit,
            "effort": args.effort,
            "max_new": args.max_new,
            "kv_mode": args.kv_mode,
            "pass_k": args.pass_k,
            "seed": args.seed,
        },
        "suite_coverage": suite_meta,
        "results": results,
    }
    md = _render_md(summary, before)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "summary.md").write_text(md)
    print(md, end="")


if __name__ == "__main__":
    main()
