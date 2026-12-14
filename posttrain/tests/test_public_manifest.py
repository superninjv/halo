"""Pytest suite for ``posttrain/public_calibration_manifest.py``."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
POSTTRAIN_DIR = REPO_ROOT / "posttrain"
if str(POSTTRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(POSTTRAIN_DIR))

import public_calibration_manifest as pcm


def test_default_manifest_passes_provenance_gate() -> None:
    manifest = pcm.build_default_manifest()
    pcm.validate_manifest(manifest)

    assert manifest.schema_version == "public_calibration_manifest.v2"
    assert manifest.zero_private_data_attestation is True
    assert set(manifest.trellis_quant_targets) == {"v996-kkt", "v915-kkt"}

    for src in manifest.sources:
        assert src.is_private is False
        assert src.url.startswith("https://")
        if src.ingest_policy == "catalogue_only":
            assert src.license in (pcm.ALLOWED_PUBLIC_LICENSES | pcm.CATALOGUE_ONLY_UNVERIFIED_LICENSES)
        else:
            assert src.license in pcm.ALLOWED_PUBLIC_LICENSES


def test_only_three_clean_profiles_and_zero_noisy_book_dumps() -> None:
    manifest = pcm.build_default_manifest()
    pmap = manifest.profile_map()
    smap = manifest.source_map()

    assert set(pmap.keys()) == {"public_long1_cal", "public_held1_eval", "public_highctx_v1"}

    for pid, prof in pmap.items():
        for sid in prof.source_weights:
            src = smap[sid]
            assert src.ingest_policy in ("upstream", "per_item"), f"{pid} contains stubbed source {sid}"

    banned_sources = {
        "baxbench_train_scenarios",
        "baxbench_heldout_scenarios",
        "sky130_pdk",
        "ecfr_full_titles",
        "gao_reports",
        "synthetic_nebius_security_patches",
        "synthetic_openrouter_formal_reasoning",
        "common_pile_pressbooks",
        "common_pile_pre1929_books",
        "common_pile_public_domain_review",
    }
    assert banned_sources.isdisjoint(smap.keys())


def test_default_manifest_covers_verified_sources_and_filtered_books() -> None:
    manifest = pcm.build_default_manifest()
    smap = manifest.source_map()

    verified_hf = {
        "hermes_agent_reasoning_traces": ("lambda/hermes-agent-reasoning-traces", "Apache-2.0", "upstream"),
        "nebius_swe_agent_trajectories": ("nebius/SWE-agent-trajectories", "CC-BY-4.0", "upstream"),
        "inkling_2_small_reasoning_sft": ("mondk/Inkling-2-Small-Reasoning-Sft", "Apache-2.0", "upstream"),
        "nvidia_nemotron_post_training_v1": ("nvidia/Nemotron-Post-Training-Dataset-v1", "CC-BY-4.0", "upstream"),
        "numinamath_cot": ("AI-MO/NuminaMath-CoT", "Apache-2.0", "upstream"),
        "deepmind_code_contests": ("deepmind/code_contests", "CC-BY-4.0", "upstream"),
        "baai_taco": ("BAAI/TACO", "Apache-2.0", "upstream"),
        "open_r1_math_220k": ("open-r1/OpenR1-Math-220k", "Apache-2.0", "upstream"),
        "open_r1_codeforces_cots": ("open-r1/codeforces-cots", "CC-BY-4.0", "upstream"),
        "nvidia_nemotron_rl_ultra": ("nvidia/Nemotron-RL-Ultra-Training-Blends", "CC-BY-4.0", "upstream"),
        "common_pile_doab": ("common-pile/doab_filtered", "CC-BY-4.0", "per_item"),
        "common_pile_gutenberg": ("common-pile/project_gutenberg_filtered", "Public-Domain", "per_item"),
        "common_pile_arxiv_papers": ("common-pile/arxiv_papers_filtered", "CC-BY-4.0", "per_item"),
        "common_pile_pes2o": ("common-pile/peS2o_filtered", "CC-BY", "per_item"),
        "common_pile_caselaw": ("common-pile/caselaw_access_project_filtered", "Public-Domain", "per_item"),
        "common_pile_peps": ("common-pile/python_enhancement_proposals_filtered", "Public-Domain", "per_item"),
    }
    assert "openstax_stem_ccby" in smap and smap["openstax_stem_ccby"].license == "CC-BY-4.0"
    assert "openstax_stem_eval_slice" in smap and smap["openstax_stem_eval_slice"].split_role == "eval_heldout"
    for sid, (repo, lic, policy) in verified_hf.items():
        assert sid in smap
        assert smap[sid].hf_repo_id == repo
        assert smap[sid].license == lic
        assert smap[sid].ingest_policy == policy

    assert len(smap["arxiv_public_tex_ccby"].arxiv_ids) >= 12
    assert len(smap["arxiv_public_tex_eval_slice"].arxiv_ids) >= 6
    assert "2312.00752v2" in smap["arxiv_public_tex_eval_slice"].arxiv_ids
    assert smap["curl_eval_slice"].license == "curl"
    assert smap["postgres_eval_slice"].license == "PostgreSQL"


def test_unverified_and_openrail_traces_are_strictly_catalogue_only() -> None:
    manifest = pcm.build_default_manifest()
    smap = manifest.source_map()
    held_audit_ids = {
        "allenai_big_reasoning_traces": ("allenai/big-reasoning-traces", "Pending-License-Verification"),
        "chankhavu_imo_reasoning_traces": ("imo2026-challenge/chankhavu-imo-reasoning-traces", "Pending-License-Verification"),
        "nielsr_inkling_url_agent_traces": ("nielsr/inkling-2-mini-url-agent-traces", "Pending-License-Verification"),
        "cot_eval_traces_v2": ("cot-leaderboard/cot-eval-traces-2.0", "OpenRAIL"),
        "common_pile_comma_v01": ("common-pile/comma_v0.1_training_dataset", "Pending-License-Verification"),
    }
    active_profile_sources = {sid for prof in manifest.profiles for sid in prof.source_weights}
    for sid, (repo, expected_lic) in held_audit_ids.items():
        entry = smap[sid]
        assert entry.hf_repo_id == repo
        assert entry.license == expected_lic
        assert entry.ingest_policy == "catalogue_only"
        assert sid not in active_profile_sources
        with pytest.raises(pcm.ProvenanceViolationError, match="license"):
            pcm.validate_source_entry(dataclasses.replace(entry, ingest_policy="upstream"), all_source_ids=set(smap))


def test_phase_profiles_highctx_domain_ratios_and_disjointness() -> None:
    manifest = pcm.build_default_manifest()
    pmap = manifest.profile_map()

    assert pmap["public_long1_cal"].sequence_length == 16385
    assert pmap["public_held1_eval"].sequence_length == 16385
    assert pmap["public_highctx_v1"].sequence_length == 32768

    highctx_domains = pcm.profile_domain_breakdown(manifest, "public_highctx_v1")
    assert set(highctx_domains) == set(pcm.HIGHCTX_V1_DOMAIN_TARGETS)
    for domain, target in pcm.HIGHCTX_V1_DOMAIN_TARGETS.items():
        assert highctx_domains[domain] == pytest.approx(target, abs=1e-6)

    for profile_id in ("public_long1_cal", "public_held1_eval", "public_highctx_v1"):
        plan = pcm.build_profile_sampling_plan(manifest, profile_id)
        assert sum(a["allocated_sequences"] for a in plan["allocations"]) == plan["target_sequences"]
        assert sum(a["allocated_tokens"] for a in plan["allocations"]) == plan["target_tokens"]

    eval_sources = set(pmap["public_held1_eval"].source_weights)
    assert eval_sources.isdisjoint(pmap["public_long1_cal"].source_weights)
    assert eval_sources.isdisjoint(pmap["public_highctx_v1"].source_weights)


_SYNTHETIC_USER_HOME = chr(47) + "home" + chr(47) + "user"


@pytest.mark.parametrize(
    "bad_override,expected_substr",
    [
        ({"license": ""}, "license"),
        ({"license": "PROPRIETARY"}, "license"),
        ({"license": "OpenRAIL"}, "license"),
        ({"license": "Pending-License-Verification"}, "license"),
        ({"url": f"file://{_SYNTHETIC_USER_HOME}/private_data.jsonl"}, "https://"),
        ({"url": "s3://private-bucket/corpus"}, "https://"),
        ({"url": "https://internal.corp/secret"}, "Private/local"),
        ({"description": f"Copied from {_SYNTHETIC_USER_HOME}/internal_dump/"}, "local_unix_path"),
        ({"description": "Copied from /srv/storage/prose-corpus/"}, "local_unix_path"),
        ({"description": "Includes MedMCQA medical items"}, "excluded_corpus"),
        ({"description": "Includes PubMed clinical dumps"}, "excluded_corpus"),
        ({"is_private": True}, "is_private=True"),
        ({"hf_repo_id": None}, "hf_repo_id"),
    ],
)
def test_provenance_gate_rejects_private_or_unlicensed_entries(
    bad_override: dict, expected_substr: str
) -> None:
    manifest = pcm.build_default_manifest()
    base_entry = manifest.source_map()["common_pile_pes2o"]
    corrupted = dataclasses.replace(base_entry, **bad_override)
    with pytest.raises(pcm.ProvenanceViolationError, match=expected_substr):
        pcm.validate_source_entry(corrupted, all_source_ids=set(manifest.source_map()))


def test_provenance_gate_rejects_eval_leakage_openrail_and_arxiv_overlap(tmp_path: Path) -> None:
    manifest = pcm.build_default_manifest()
    data = manifest.to_dict()

    good_json = tmp_path / "good_manifest.json"
    good_json.write_text(json.dumps(data), encoding="utf-8")
    assert pcm.main(["--check-file", str(good_json)]) == 0

    leaked = json.loads(json.dumps(data))
    weights = leaked["profiles"][0]["source_weights"]
    weights["curl_eval_slice"] = 0.02
    weights["arxiv_public_tex_ccby"] = round(weights["arxiv_public_tex_ccby"] - 0.02, 6)
    with pytest.raises(pcm.ProvenanceViolationError, match="held-out eval source"):
        pcm.load_manifest_from_dict(leaked)

    openrail_prof = json.loads(json.dumps(data))
    weights = openrail_prof["profiles"][0]["source_weights"]
    weights["cot_eval_traces_v2"] = 0.02
    weights["arxiv_public_tex_ccby"] = round(weights["arxiv_public_tex_ccby"] - 0.02, 6)
    with pytest.raises(pcm.ProvenanceViolationError, match="catalogue_only"):
        pcm.load_manifest_from_dict(openrail_prof)

    arxiv_overlap = json.loads(json.dumps(data))
    for src in arxiv_overlap["sources"]:
        if src["source_id"] == "arxiv_public_tex_eval_slice":
            src["arxiv_ids"].append("2405.21060v1")
    with pytest.raises(pcm.ProvenanceViolationError, match="arXiv train/eval overlap"):
        pcm.load_manifest_from_dict(arxiv_overlap)
