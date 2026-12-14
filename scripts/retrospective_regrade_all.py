#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Zero-GPU retrospective re-grader for saved Core-18 and SynRL-Hard JSONL generations.

Re-grades saved model outputs under the patched graders in ``SYNRL_TASKS_DIR``
(with ``REDSTONE_BENCH_ROOT`` propagated into worker processes), compares every
task against its existing graded artifact, and emits a crisp Before vs. After
diff table per model and per domain.

Safe by default: writes re-graded JSONs into ``--out-dir`` without touching
original artifacts unless ``--in-place`` is explicitly passed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Ensure halo/ and halo-private/ imports work from any cwd.
_HALO_PRIVATE_ROOT = Path(__file__).resolve().parents[1]
if str(_HALO_PRIVATE_ROOT) not in sys.path:
    sys.path.insert(0, str(_HALO_PRIVATE_ROOT))


def _load_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return rows
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = ln.strip()
        if not raw:
            continue
        rec = json.loads(raw)
        rid = str(rec.get("id") or "")
        if rid:
            rows[rid] = rec
    return rows


def _extract_answer_text(rec: dict[str, Any] | None, *, require_eos: bool) -> tuple[str, str]:
    """Return (answer_text, finish_reason) matching canonical eval grading rules."""
    if not rec:
        return "", "missing"
    fr = str(rec.get("finish_reason") or "missing")
    if require_eos and fr not in ("eos", "stop"):
        return "", fr
    text = str(rec.get("final_text") or "")
    return text, fr


def _grade_core_worker(args: tuple[dict[str, Any], str, str, str, str]) -> dict[str, Any]:
    task_row, answer, tasks_dir, redstone_root, rsie_root = args
    if redstone_root:
        os.environ["REDSTONE_BENCH_ROOT"] = redstone_root
    if rsie_root:
        os.environ["RSIE_BENCH_ROOT"] = rsie_root
    if tasks_dir:
        os.environ["SYNRL_TASKS_DIR"] = tasks_dir

    # Keep halo-private off sys.path in worker processes so graders use synoros-tasks/envs/sandbox
    # cleanly without triggering halo/__init__.py's transformers hub_kernels patch.
    hp_str = str(_HALO_PRIVATE_ROOT)
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != Path(hp_str).resolve()]

    # Import canonical synoros-tasks loader directly from SYNRL_TASKS_DIR.
    tpath = Path(tasks_dir).expanduser().resolve()
    loader_root = tpath.parent if (tpath.name == "public_halo" and (tpath.parent / "loader.py").is_file()) else tpath
    for p in (str(loader_root / "envs"), str(loader_root)):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)
    import loader as syn_loader  # noqa: PLC0415

    if not answer.strip():
        return {"passed": False, "reward": 0.0, "infra_error": False, "diagnostics": "empty_final_text"}
    try:
        out = dict(syn_loader.grade_row(task_row, answer, tasks_dir=tpath))
        out.setdefault("infra_error", False)
        return out
    except Exception as exc:
        return {
            "passed": False,
            "reward": 0.0,
            "infra_error": True,
            "diagnostics": f"INFRA_ERROR({type(exc).__name__}): {str(exc)[:240]}",
        }


def _grade_synrl_hard_worker(args: tuple[dict[str, Any], str, str, str, str]) -> dict[str, Any]:
    manifest_row, answer, tasks_dir, redstone_root, rsie_root = args
    if redstone_root:
        os.environ["REDSTONE_BENCH_ROOT"] = redstone_root
    if rsie_root:
        os.environ["RSIE_BENCH_ROOT"] = rsie_root
    if tasks_dir:
        os.environ["SYNRL_TASKS_DIR"] = tasks_dir

    hp_str = str(_HALO_PRIVATE_ROOT)
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != Path(hp_str).resolve()]

    tpath = Path(tasks_dir).expanduser().resolve()
    for cand in (tpath / "envs", tpath.parent / "envs"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
            break
    from rlvr import halo_public_tasks as hpt  # noqa: PLC0415

    if not answer.strip():
        return {"passed": False, "reward": 0.0, "infra_error": False, "diagnostics": "empty_final_text"}
    try:
        out = dict(hpt.grade_row(manifest_row, answer))
        out.setdefault("infra_error", False)
        return out
    except Exception as exc:
        return {
            "passed": False,
            "reward": 0.0,
            "infra_error": True,
            "diagnostics": f"INFRA_ERROR({type(exc).__name__}): {str(exc)[:240]}",
        }


def _discover_core_runs(results_root: Path) -> list[tuple[str, Path]]:
    """Discover all saved public_halo_core.jsonl model directories under results_root."""
    runs: list[tuple[str, Path]] = []
    candidates = [
        ("base_nvfp4", results_root / "base_nvfp4_20261213" / "panel"),
        ("t3_pre_rl_198", results_root / "public_halo_panel_20261213" / "t3_pre_rl_198"),
        ("ckpt_r0015_v14", results_root / "public_halo_panel_20261213" / "ckpt_r0015_v14" / "panel"),
        ("gpt_6_2_sol", results_root / "public_halo_panel_20261213" / "gpt_6_2_sol"),
        ("gpt_6_luna", results_root / "public_halo_panel_20261213" / "gpt_6_luna"),
        ("deepseek_v4_1_flash", results_root / "public_halo_panel_20261213" / "deepseek_v4_1_flash"),
        ("muse_ember_11_free", results_root / "public_halo_panel_20261213" / "muse_ember_11_free"),
        ("subq_savant_14_free", results_root / "public_halo_panel_20261213" / "subq_savant_14_free"),
        ("beam_contributor", results_root / "public_halo_panel_20261213" / "beam_contributor"),
    ]
    # Also auto-discover any newer ckpt_r* / final_* panels.
    panel_root = results_root / "public_halo_panel_20261213"
    seen_dirs = {p.resolve() for _, p in candidates if p.is_dir()}
    if panel_root.is_dir():
        for sub in sorted(panel_root.iterdir()):
            if not sub.is_dir() or not (sub.name.startswith("ckpt_r") or sub.name.startswith("final_")):
                continue
            for cand in (sub / "panel", sub):
                if (cand / "public_halo_core.jsonl").is_file() and cand.resolve() not in seen_dirs:
                    candidates.append((sub.name, cand))
                    seen_dirs.add(cand.resolve())
                    break
    for label, pdir in candidates:
        if (pdir / "public_halo_core.jsonl").is_file():
            runs.append((label, pdir))
    return runs


def _discover_synrl_hard_runs(results_root: Path, *, include_legacy: bool = False) -> list[tuple[str, Path]]:
    """Discover all saved synrl_hard.jsonl model directories under results_root."""
    runs: list[tuple[str, Path]] = []
    candidates = [
        ("base_nvfp4", results_root / "base_nvfp4_20261213" / "nonsat"),
        ("t3_pre_rl", results_root / "public_halo_panel_20261213" / "t3_pre_rl_nonsat"),
        ("ckpt_r0015_v14", results_root / "public_halo_panel_20261213" / "ckpt_r0015_v14" / "nonsat"),
        ("gguf_q2_k_xl", results_root / "gguf_g4_gpu_t06_uncapped_e06_20261213" / "gsq-rco-q2-k-xl"),
    ]
    ref_root = results_root / "ref_evals_20261213"
    if ref_root.is_dir():
        for sub in sorted(ref_root.iterdir()):
            if sub.is_dir() and (sub / "synrl_hard.jsonl").is_file():
                candidates.append((f"api_{sub.name}", sub))
    if include_legacy:
        leg_root = results_root / "nonsat_v2_stage5d_t06_20261213" / "nonsat_v2_stage5d"
        if leg_root.is_dir():
            for sub in sorted(leg_root.iterdir()):
                if sub.is_dir() and (sub / "synrl_hard.jsonl").is_file():
                    candidates.append((f"legacy16k_{sub.name}", sub))
    for label, sdir in candidates:
        if (sdir / "synrl_hard.jsonl").is_file():
            runs.append((label, sdir))
    return runs


def _summarize_core_graded(graded: list[dict[str, Any]]) -> dict[str, Any]:
    by_dom: dict[str, dict[str, Any]] = {}
    passed = infra = eos = missing = 0
    for r in graded:
        dom = str(r["domain"])
        d = by_dom.setdefault(dom, {"passed": 0, "total": 0, "eos": 0, "infra_errors": 0, "missing": 0})
        d["total"] += 1
        if r.get("passed"):
            passed += 1
            d["passed"] += 1
        if r.get("infra_error"):
            infra += 1
            d["infra_errors"] += 1
        fr = str(r.get("finish_reason") or "missing")
        if fr in ("eos", "stop"):
            eos += 1
            d["eos"] += 1
        elif fr == "missing":
            missing += 1
            d["missing"] += 1
    for d in by_dom.values():
        d["pass_rate"] = round(d["passed"] / max(1, d["total"]), 4)
    tot = len(graded)
    macro = sum(d["passed"] / max(1, d["total"]) for d in by_dom.values()) / max(1, len(by_dom))
    return {
        "passed": passed,
        "total": tot,
        "micro_pass_rate": round(passed / max(1, tot), 4),
        "macro_pass_rate": round(macro, 4),
        "eos": eos,
        "infra_errors": infra,
        "missing": missing,
        "headline_valid": (missing == 0 and infra == 0),
        "grader_audit_version": "v2_post_fix",
        "by_domain": dict(sorted(by_dom.items())),
    }


def _regrade_core_run(
    label: str,
    run_dir: Path,
    bundle_items: list[dict[str, Any]],
    *,
    domains_filter: set[str] | None,
    tasks_dir: str,
    redstone_root: str,
    rsie_root: str,
    workers: int,
    out_root: Path | None,
    in_place: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_by_id = _load_jsonl_by_id(run_dir / "public_halo_core.jsonl")
    old_graded_list = _load_json(run_dir / "panel_graded_core.json") or []
    old_by_id = {str(r.get("id") or ""): r for r in old_graded_list if isinstance(r, dict)}

    selected = [it for it in bundle_items if not domains_filter or it["domain"] in domains_filter]
    work = []
    meta_rows = []
    for it in selected:
        rec = raw_by_id.get(str(it["id"]))
        # Core-18 API and local runs both store `final_text`; allow non-empty final_text on eos/stop.
        ans, fr = _extract_answer_text(rec, require_eos=True)
        work.append((it, ans, tasks_dir, redstone_root, rsie_root))
        meta_rows.append((it, rec, fr))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(_grade_core_worker, work))

    new_graded: list[dict[str, Any]] = []
    flips_up: list[str] = []
    flips_down: list[str] = []
    dom_before: dict[str, int] = {}
    dom_after: dict[str, int] = {}
    dom_tot: dict[str, int] = {}

    for (it, rec, fr), out in zip(meta_rows, outcomes):
        rid = str(it["id"])
        dom = str(it["domain"])
        is_infra = bool(out.get("infra_error"))
        new_ok = bool(out.get("passed")) and not is_infra
        old_ok = bool((old_by_id.get(rid) or {}).get("passed"))
        dom_tot[dom] = dom_tot.get(dom, 0) + 1
        dom_before[dom] = dom_before.get(dom, 0) + int(old_ok)
        dom_after[dom] = dom_after.get(dom, 0) + int(new_ok)
        if new_ok and not old_ok:
            flips_up.append(rid)
        elif old_ok and not new_ok:
            flips_down.append(rid)
        new_graded.append(
            {
                "id": rid,
                "domain": dom,
                "passed": new_ok,
                "infra_error": is_infra,
                "reward": float(out.get("reward", 0.0)),
                "finish_reason": fr,
                "output_tokens": int((rec or {}).get("output_tokens") or 0),
                "diagnostics": str(out.get("diagnostics", ""))[:240],
            }
        )

    summary_core = _summarize_core_graded(new_graded)
    old_pass = sum(dom_before.values())
    new_pass = sum(dom_after.values())
    wall_s = round(time.perf_counter() - t0, 2)

    # Save non-destructively to --out-dir, or update in-place only when full 18-domain + --in-place.
    if out_root is not None:
        dst = out_root / "core_18" / label
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "panel_graded_core.json").write_text(json.dumps(new_graded, indent=2) + "\n", encoding="utf-8")
        (dst / "core_summary.json").write_text(json.dumps(summary_core, indent=2) + "\n", encoding="utf-8")
    if in_place and not domains_filter:
        (run_dir / "panel_graded_core.json").write_text(json.dumps(new_graded, indent=2) + "\n", encoding="utf-8")
        ps_path = run_dir / "panel_summary.json"
        ps = _load_json(ps_path) or {}
        ps["core_18_domains"] = summary_core
        ps_path.write_text(json.dumps(ps, indent=2) + "\n", encoding="utf-8")

    return {
        "suite": "core_18",
        "model": label,
        "evaluated": len(selected),
        "before_passed": old_pass,
        "after_passed": new_pass,
        "delta": new_pass - old_pass,
        "infra_errors": summary_core["infra_errors"],
        "flips_up": flips_up,
        "flips_down": flips_down,
        "by_domain_delta": {
            d: {"before": dom_before[d], "after": dom_after[d], "total": dom_tot[d], "delta": dom_after[d] - dom_before[d]}
            for d in sorted(dom_tot)
            if dom_after[d] != dom_before[d]
        },
        "wall_s": wall_s,
    }


def _regrade_synrl_hard_run(
    label: str,
    run_dir: Path,
    sh_items: list[dict[str, Any]],
    *,
    domains_filter: set[str] | None,
    tasks_dir: str,
    redstone_root: str,
    rsie_root: str,
    workers: int,
    out_root: Path | None,
    in_place: bool,
    jsonl_name: str = "synrl_hard.jsonl",
    graded_name: str = "synrl_hard_graded.json",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_by_id = _load_jsonl_by_id(run_dir / jsonl_name)
    old_graded_list = _load_json(run_dir / graded_name) or []
    old_by_id = {str(r.get("id") or ""): r for r in old_graded_list if isinstance(r, dict)}

    selected = [it for it in sh_items if not domains_filter or it["domain"] in domains_filter]
    work = []
    meta_rows = []
    for it in selected:
        rec = raw_by_id.get(str(it["id"]))
        ans, fr = _extract_answer_text(rec, require_eos=True)
        work.append((it["manifest_row"], ans, tasks_dir, redstone_root, rsie_root))
        meta_rows.append((it, rec, fr))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(_grade_synrl_hard_worker, work))

    new_graded: list[dict[str, Any]] = []
    flips_up: list[str] = []
    flips_down: list[str] = []
    dom_before: dict[str, int] = {}
    dom_after: dict[str, int] = {}
    dom_tot: dict[str, int] = {}
    infra_n = 0

    for (it, rec, fr), out in zip(meta_rows, outcomes):
        rid = str(it["id"])
        dom = str(it["domain"])
        is_infra = bool(out.get("infra_error"))
        if is_infra:
            infra_n += 1
        new_ok = bool(out.get("passed")) and not is_infra
        old_ok = bool((old_by_id.get(rid) or {}).get("passed"))
        dom_tot[dom] = dom_tot.get(dom, 0) + 1
        dom_before[dom] = dom_before.get(dom, 0) + int(old_ok)
        dom_after[dom] = dom_after.get(dom, 0) + int(new_ok)
        if new_ok and not old_ok:
            flips_up.append(rid)
        elif old_ok and not new_ok:
            flips_down.append(rid)
        new_graded.append(
            {
                "id": rid,
                "domain": dom,
                "passed": new_ok,
                "infra_error": is_infra,
                "reward": float(out.get("reward", 0.0)),
                "finish_reason": fr,
                "output_tokens": int((rec or {}).get("output_tokens") or 0),
                "diagnostics": str(out.get("diagnostics", ""))[:240],
            }
        )

    old_pass = sum(dom_before.values())
    new_pass = sum(dom_after.values())
    wall_s = round(time.perf_counter() - t0, 2)

    if out_root is not None:
        dst = out_root / "synrl_hard" / label
        dst.mkdir(parents=True, exist_ok=True)
        (dst / graded_name).write_text(json.dumps(new_graded, indent=2) + "\n", encoding="utf-8")
    if in_place and not domains_filter:
        (run_dir / graded_name).write_text(json.dumps(new_graded, indent=2) + "\n", encoding="utf-8")
        # Keep cached summary.json (if present) in sync with row-level graded totals
        sp = run_dir / "summary.json"
        if sp.is_file():
            sdata = _load_json(sp)
            if isinstance(sdata, dict):
                s_sh = (sdata.get("suites") or {}).get("synrl_hard")
                if isinstance(s_sh, dict):
                    s_sh["passed"] = new_pass
                    s_sh["infra_errors"] = infra_n
                    sp.write_text(json.dumps(sdata, indent=2) + "\n", encoding="utf-8")

    return {
        "suite": "synrl_hard",
        "model": label,
        "evaluated": len(selected),
        "before_passed": old_pass,
        "after_passed": new_pass,
        "delta": new_pass - old_pass,
        "infra_errors": infra_n,
        "flips_up": flips_up,
        "flips_down": flips_down,
        "by_domain_delta": {
            d: {"before": dom_before[d], "after": dom_after[d], "total": dom_tot[d], "delta": dom_after[d] - dom_before[d]}
            for d in sorted(dom_tot)
            if dom_after[d] != dom_before[d]
        },
        "wall_s": wall_s,
    }


def _print_diff_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Retrospective Re-Grade Before vs. After Diff Report",
        "",
        "| Suite | Model | Evaluated | Before | After | Delta | Infra Err | Wall (s) | Changed Domains |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        chg = ", ".join(
            f"{d} {v['before']}->{v['after']}/{v['total']} ({v['delta']:+d})"
            for d, v in r["by_domain_delta"].items()
        ) or "none"
        lines.append(
            f"| `{r['suite']}` | `{r['model']}` | {r['evaluated']} | {r['before_passed']} | "
            f"**{r['after_passed']}** | **{r['delta']:+d}** | {r['infra_errors']} | {r['wall_s']:.1f} | {chg} |"
        )
    lines.append("")
    for r in results:
        if r["flips_up"] or r["flips_down"]:
            lines.append(f"- **`{r['suite']}` / `{r['model']}`**: `+{len(r['flips_up'])}` up {r['flips_up'][:8]}; `-{len(r['flips_down'])}` down {r['flips_down'][:8]}")
    return "\n".join(lines) + "\n"


def _load_env_str():
    """Load halo/env.py stdlib-only without triggering halo/__init__.py's transformers import."""
    import importlib.util as _ilu

    env_py = _HALO_PRIVATE_ROOT / "halo" / "env.py"
    if env_py.is_file():
        spec = _ilu.spec_from_file_location("_halo_env_stdlib", env_py)
        if spec and spec.loader:
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.env_str
    return lambda name, default=None: os.environ.get(name) or default


def main(argv: list[str] | None = None) -> int:
    _env_str = _load_env_str()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=Path(_env_str("HALO_RESULTS_ROOT", ".") or "."))
    ap.add_argument("--tasks-dir", type=Path, default=Path(_env_str("SYNRL_TASKS_DIR", "") or "."))
    ap.add_argument("--redstone-root", type=Path, default=Path(_env_str("REDSTONE_BENCH_ROOT", "") or "."))
    ap.add_argument("--rsie-root", type=Path, default=Path(_env_str("RSIE_BENCH_ROOT", "") or "."))
    ap.add_argument("--core-bundle", type=Path, default=None, help="Path to public_halo_eval_bundle.json")
    ap.add_argument("--synrl-hard-bundle", type=Path, default=None, help="Path to ref_eval_prompts_v1.json")
    ap.add_argument("--suite", choices=("core", "synrl_hard", "both"), default="both")
    ap.add_argument("--models", type=str, default="", help="Comma-separated model labels filter")
    ap.add_argument("--domains", type=str, default="", help="Comma-separated domain filter (e.g. prose_antislop,doc_format_edu)")
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4) // 2)))
    ap.add_argument("--out-dir", type=Path, default=None, help="Safe non-destructive output directory")
    ap.add_argument("--in-place", action="store_true", help="Overwrite panel_graded_core.json / synrl_hard_graded.json in-place (full runs only)")
    ap.add_argument("--include-legacy", action="store_true", help="Also re-grade legacy 16K-capped synrl_hard runs")
    args = ap.parse_args(argv)

    root = args.results_root.resolve()
    tasks_dir = str(args.tasks_dir.resolve())
    redstone_root = str(args.redstone_root.resolve()) if str(args.redstone_root) != "." else ""
    rsie_root = str(args.rsie_root.resolve()) if str(args.rsie_root) != "." else ""
    models_filter = {m.strip() for m in args.models.split(",") if m.strip()}
    domains_filter = {d.strip() for d in args.domains.split(",") if d.strip()} or None

    results: list[dict[str, Any]] = []

    if args.suite in ("core", "both"):
        core_bundle_path = args.core_bundle
        if core_bundle_path is None:
            for cand in (
                root / "public_halo_panel_20261213/gpt_6_2_sol/public_halo_eval_bundle.json",
                root / "base_nvfp4_20261213/panel/public_halo_eval_bundle.json",
            ):
                if cand.is_file():
                    core_bundle_path = cand
                    break
        if core_bundle_path is None or not core_bundle_path.is_file():
            raise FileNotFoundError("Provide --core-bundle pointing to public_halo_eval_bundle.json")
        # Hydrate canonical eval rows (with `seed`, `split`, and updated meta) from SYNRL_TASKS_DIR/loader.py.
        tpath = Path(tasks_dir)
        loader_root = tpath.parent if (tpath.name == "public_halo" and (tpath.parent / "loader.py").is_file()) else tpath
        if str(loader_root) not in sys.path:
            sys.path.insert(0, str(loader_root))
        import loader as syn_loader  # noqa: PLC0415

        canonical_by_id = {str(r["id"]): r for r in syn_loader.load_tasks(tpath, split="eval")}
        raw_bundle = list(json.loads(core_bundle_path.read_text(encoding="utf-8"))["public_halo_core"])
        core_items = [canonical_by_id.get(str(it["id"]), it) for it in raw_bundle]
        for label, rdir in _discover_core_runs(root):
            if models_filter and label not in models_filter:
                continue
            res = _regrade_core_run(
                label,
                rdir,
                core_items,
                domains_filter=domains_filter,
                tasks_dir=tasks_dir,
                redstone_root=redstone_root,
                rsie_root=rsie_root,
                workers=args.workers,
                out_root=args.out_dir,
                in_place=args.in_place,
            )
            results.append(res)
            print(f"[core_18] {label}: {res['before_passed']} -> {res['after_passed']}/{res['evaluated']} ({res['delta']:+d}, infra={res['infra_errors']}, {res['wall_s']}s)", flush=True)

    if args.suite in ("synrl_hard", "both"):
        sh_bundle_path = args.synrl_hard_bundle
        if sh_bundle_path is None or not sh_bundle_path.is_file():
            raise FileNotFoundError("Provide --synrl-hard-bundle pointing to ref_eval_prompts_v1.json")
        sh_items = list(json.loads(sh_bundle_path.read_text(encoding="utf-8"))["synrl_hard"])
        for label, rdir in _discover_synrl_hard_runs(root, include_legacy=args.include_legacy):
            if models_filter and label not in models_filter:
                continue
            res = _regrade_synrl_hard_run(
                label,
                rdir,
                sh_items,
                domains_filter=domains_filter,
                tasks_dir=tasks_dir,
                redstone_root=redstone_root,
                rsie_root=rsie_root,
                workers=args.workers,
                out_root=args.out_dir,
                in_place=args.in_place,
            )
            results.append(res)
            print(f"[synrl_hard] {label}: {res['before_passed']} -> {res['after_passed']}/{res['evaluated']} ({res['delta']:+d}, infra={res['infra_errors']}, {res['wall_s']}s)", flush=True)

    report = _print_diff_report(results)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "regrade_diff_report.md").write_text(report, encoding="utf-8")
        (args.out_dir / "regrade_diff_report.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write("\n" + report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
