"""Offline tests of the public 3-dataset CLI, provenance, decontamination, and isolation."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest

POSTTRAIN = Path(__file__).resolve().parents[1]
if str(POSTTRAIN) not in sys.path:
    sys.path.insert(0, str(POSTTRAIN))

import build_public_dataset as build
import public_calibration_manifest as manifest


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("offline test attempted to contact a public upstream")

    monkeypatch.setattr(build, "download", fail)


def run(tmp_path, mode, profile=None, *args):
    cli = ["--mode", mode, "--output-dir", str(tmp_path), "--max-records-per-source", "2"]
    if profile:
        cli += ["--profile", profile]
    return build.main(cli + list(args))


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def receipt_from(tmp_path):
    return json.loads((tmp_path / build.RECEIPT).read_bytes())


def reseal_receipt(tmp_path, receipt):
    receipt.pop("receipt_sha256")
    receipt["receipt_sha256"] = build.sha256(build.json_bytes(receipt))
    (tmp_path / build.RECEIPT).write_bytes(build.json_bytes(receipt) + b"\n")


def test_plan_supports_all_three_canonical_profiles(tmp_path, capsys):
    assert run(tmp_path, "plan", "public_long1_cal", "--seed", "123") == 0
    long1 = json.loads(capsys.readouterr().out)
    assert long1["sequence_length"] == 16385
    assert long1["target_sequences"] == sum(a["allocated_sequences"] for a in long1["allocations"]) == 512
    assert long1["target_tokens"] == 512 * 16385
    assert long1["seed"] == 123
    assert long1["partition"]["eval_start"] == 90
    assert all(a["license"] in manifest.ALLOWED_PUBLIC_LICENSES and a["max_records"] == 2 for a in long1["allocations"])

    assert run(tmp_path, "plan", "public_held1_eval") == 0
    held1 = json.loads(capsys.readouterr().out)
    assert held1["sequence_length"] == 16385
    assert held1["target_sequences"] == sum(a["allocated_sequences"] for a in held1["allocations"]) == 256

    assert run(tmp_path, "plan", "public_highctx_v1") == 0
    highctx = json.loads(capsys.readouterr().out)
    assert highctx["sequence_length"] == 32768
    assert highctx["target_sequences"] == sum(a["allocated_sequences"] for a in highctx["allocations"]) == 32000
    assert highctx["domain_breakdown"] == manifest.HIGHCTX_V1_DOMAIN_TARGETS
    assert highctx["highctx_queues"]["wave1_64k"]["prompt_buckets"] == list(build.PROMPT_BUCKETS)
    assert highctx["highctx_queues"]["ultra_1m"]["context_bands"] == list(build.ULTRA_1M_BUCKETS)
    assert not list(tmp_path.iterdir())


def test_dry_run_outputs_are_reproducible_and_verified(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    assert run(first, "dry-run") == run(second, "dry-run") == 0
    receipt = receipt_from(first)
    assert receipt["profile_id"] == "public_long1_cal"
    assert receipt["input_kind"] == "synthetic_fixture"
    assert receipt["zero_private_nc_nd_attestation"] is True
    assert receipt == receipt_from(second)
    expected_sources = len(manifest.build_default_manifest().profile_map()["public_long1_cal"].source_weights)
    rows = jsonl(first / "public_long1_cal.jsonl")
    assert len(rows) == receipt["count"] == sum(entry["count"] for entry in receipt["sources"].values()) == expected_sources * 2
    for row in rows:
        assert row["sha256"] == hashlib.sha256(row["text"].encode()).hexdigest()
        assert row["char_len"] == len(row["text"])
        assert row["url"].startswith("https://") and row["license"] == "CC0-1.0"
    assert json.loads((first / "public_long1_cal_trellis_cal.json").read_bytes()) == [row["text"] for row in rows]
    assert run(first, "verify-receipt") == 0
    assert run(first, "verify-receipt", "public_held1_eval") == 1


def test_build_healing_prompts_creates_openai_queue(tmp_path):
    out = tmp_path / "public_highctx_v1"
    assert run(out, "build-healing-prompts", "public_highctx_v1", "--offline", "--max-records-per-source", "6") == 0
    records = {row["doc_id"]: row for row in jsonl(out / "public_highctx_v1.jsonl")}
    prompts = jsonl(out / "public_highctx_v1_healing_prompts.jsonl")
    assert len({prompt["custom_id"] for prompt in prompts}) == len(prompts)
    assert len({prompt["domain"] for prompt in prompts}) == 5
    assert {prompt["target_tokens"] for prompt in prompts} == set(build.PROMPT_BUCKETS)
    for prompt in prompts:
        for reference in prompt["documents"]:
            original = records[reference["doc_id"]]
            assert original["split_role"] != "eval_heldout"
            assert original["sha256"] == reference["sha256"]
        messages = prompt["body"]["messages"]
        assert [message["role"] for message in messages] == ["system", "user"]
        estimated = sum(len(message["content"]) for message in messages) / 4 + build.PROMPT_OVERHEAD_ESTIMATE
        assert estimated == prompt["estimated_input_tokens"] == prompt["target_tokens"]
    assert run(out, "verify-receipt", "public_highctx_v1") == 0
    assert run(tmp_path / "reject_held1", "build-healing-prompts", "public_held1_eval", "--offline") == 1


def test_short_healing_inputs_pack_with_individual_attribution():
    with build.ArtifactWriter(build._file_names("public_highctx_v1", True), None) as writer:
        for index in range(3):
            text = f"Public passage {index}. " * 400
            record = {"doc_id": str(index), "doc_key": build.content_key(text), "text": text, "char_len": len(text),
                      "license": "CC0-1.0", "url": "https://example.org/document", "source_id": "sample",
                      "sha256": build.sha256_text(text)}
            writer.queue_prompt(record, "public_books", 12)
        assert writer.prompt_counts == {"4096": 1}
        assert not writer.pending


def test_public_held1_eval_has_zero_overlap_with_long1_cal_and_highctx_v1(tmp_path):
    long1_dir, highctx_dir, held1_dir = tmp_path / "long1", tmp_path / "highctx", tmp_path / "held1"
    assert run(long1_dir, "dry-run", "public_long1_cal", "--seed", "11") == 0
    assert run(highctx_dir, "dry-run", "public_highctx_v1", "--seed", "22") == 0
    assert run(held1_dir, "dry-run", "public_held1_eval", "--seed", "33") == 0

    long1_rows = jsonl(long1_dir / "public_long1_cal.jsonl")
    highctx_rows = jsonl(highctx_dir / "public_highctx_v1.jsonl")
    held1_rows = jsonl(held1_dir / "public_held1_eval.jsonl")
    assert long1_rows and highctx_rows and held1_rows

    train_union = long1_rows + highctx_rows
    for key in ("doc_id", "doc_key", "sha256"):
        assert {row[key] for row in train_union}.isdisjoint(row[key] for row in held1_rows)
    for row in held1_rows:
        assert build.hash_bucket(row["doc_key"]) >= 90
        assert row["split_role"] == "eval_heldout"
    for row in train_union:
        assert build.hash_bucket(row["doc_key"]) < 90
        assert row["split_role"] != "eval_heldout"
    assert json.loads((held1_dir / "public_held1_eval_trellis_cal.json").read_bytes()) == []
    assert run(long1_dir, "verify-receipt", "public_long1_cal") == 0
    assert run(highctx_dir, "verify-receipt", "public_highctx_v1") == 0
    assert run(held1_dir, "verify-receipt", "public_held1_eval") == 0


def test_common_pile_book_chapters_stay_on_same_split_side():
    sources = manifest.build_default_manifest().source_map()
    train, heldout = sources["common_pile_gutenberg"], sources["common_pile_gutenberg_eval_slice"]
    eval_group = next(g for i in range(1000) if build.hash_bucket(g := f"hf:common-pile/project_gutenberg_filtered:{i}") >= 90)
    eval_text = next(t for i in range(1000) if build.hash_bucket(build.content_key(t := f"Chapter 1 public book {i}")) >= 90)
    cand = build.Candidate(
        eval_text,
        f"{build.HF}/datasets/common-pile/project_gutenberg_filtered/viewer/default/train?row=0",
        "Public-Domain",
        "https://www.gutenberg.org/ebooks/1228.txt.utf-8",
        eval_group,
    )
    assert build.make_record(cand, heldout, False)
    assert build.make_record(cand, train, False) is None
    other_ch = replace(
        cand,
        text=next(t for i in range(1000) if build.hash_bucket(build.content_key(t := f"Chapter 2 public book {i}")) < 90),
    )
    assert build.make_record(other_ch, train, False) is None
    assert build.make_record(other_ch, heldout, False) is None


def test_common_pile_license_parser_accepts_open_and_rejects_nc_nd():
    assert build.license_id("Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/") == "CC-BY-4.0"
    assert (
        build.license_id("Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/")
        == "CC-BY-SA-4.0"
    )
    assert build.license_id("Public Domain") == "Public-Domain"
    assert build.license_id("Creative Commons - Attribution Non-Commercial - https://creativecommons.org/licenses/by-nc/4.0/") is None
    assert build.license_id("CC BY-NC-SA 4.0") is None
    assert build.license_id("CC BY-ND 4.0") is None


def test_decontamination_and_24_word_near_copy_dedup(monkeypatch):
    src = manifest.build_default_manifest().source_map()["open_r1_math_220k"]
    url = f"{build.HF}/datasets/{src.hf_repo_id}/viewer/default/train?row=0"
    ev = f"{build.HF}/api/datasets/{src.hf_repo_id}"

    # Eval benchmark names & special token markers are filtered out on live builds.
    contaminated = next(
        t for i in range(200) if build.hash_bucket(build.content_key(t := f"Solve this HumanEval benchmark problem {i}.")) < 90
    )
    assert build.make_record(build.Candidate(contaminated, url, "Apache-2.0", ev), src, offline=False) is None
    special_tok = next(
        t for i in range(200) if build.hash_bucket(build.content_key(t := f"Bad <|content_text|> marker {i}.")) < 90
    )
    assert build.make_record(build.Candidate(special_tok, url, "Apache-2.0", ev), src, offline=False) is None

    # 24-word shingle near-copy filter drops documents sharing >50% of 24-word runs.
    base_words = [f"token{i}" for i in range(80)]
    doc1 = next(
        t for k in range(200)
        if build.hash_bucket(build.content_key(t := " ".join(base_words) + f" endingA{k}")) < 90
    )
    doc2 = next(
        t for k in range(200)
        if build.hash_bucket(build.content_key(t := " ".join(base_words) + f" endingB{k}")) < 90
    )

    def fake_fetch(_source, _limit):
        yield build.Candidate(doc1, url, "Apache-2.0", ev)
        yield build.Candidate(doc2, f"{build.HF}/datasets/{src.hf_repo_id}/viewer/default/train?row=1", "Apache-2.0", ev)

    monkeypatch.setitem(build.FETCHERS, "huggingface", fake_fetch)
    seen, shingles = set(), set()
    kept = list(build._source_records(src, 2, offline=False, healing=False, seen=seen, seen_shingles=shingles))
    assert len(kept) == 1


def test_deduplicates_across_sources_and_whitespace(tmp_path, monkeypatch):
    text = next(t for i in range(1000) if build.hash_bucket(build.content_key(t := f"Offline synthetic fixture (fictional); dedup {i}")) < 90)

    def duplicates(source, *_args):
        for candidate in (text, text.replace("dedup", "\n  dedup")):
            yield build.Candidate(candidate, source.url, "CC0-1.0", source.url)

    monkeypatch.setattr(build, "_fixture", duplicates)
    assert run(tmp_path, "dry-run") == 0
    assert len(jsonl(tmp_path / "public_long1_cal.jsonl")) == 1
    assert run(tmp_path, "verify-receipt") == 0


@pytest.mark.parametrize("name", ["public_long1_cal.jsonl", "public_long1_cal_trellis_cal.json", build.RECEIPT])
def test_tampered_file_or_receipt_is_rejected(tmp_path, capsys, name):
    assert run(tmp_path, "dry-run") == 0
    path = tmp_path / name
    if name == build.RECEIPT:
        receipt = receipt_from(tmp_path)
        receipt["count"] += 1
        path.write_text(json.dumps(receipt))
    else:
        with path.open("ab") as stream:
            stream.write(b" \n")
    assert run(tmp_path, "verify-receipt") == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_resealed_illicit_record_does_not_verify(tmp_path, capsys):
    assert run(tmp_path, "dry-run") == 0
    path = tmp_path / "public_long1_cal.jsonl"
    rows = jsonl(path)
    rows[0]["license"] = "CC-BY-ND-4.0"
    path.write_bytes(b"".join(build.json_bytes(row) + b"\n" for row in rows))
    receipt = receipt_from(tmp_path)
    receipt["files"][path.name] = build.sha256(path.read_bytes())
    reseal_receipt(tmp_path, receipt)
    assert run(tmp_path, "verify-receipt") == 1
    assert "non_open_license" in capsys.readouterr().err


def test_resealed_derived_artifact_still_fails(tmp_path, capsys):
    assert run(tmp_path, "dry-run") == 0
    path = tmp_path / "public_long1_cal_trellis_cal.json"
    path.write_bytes(b"[]\n")
    receipt = receipt_from(tmp_path)
    receipt["files"][path.name] = build.sha256(path.read_bytes())
    reseal_receipt(tmp_path, receipt)
    assert run(tmp_path, "verify-receipt") == 1
    assert "does not describe the verified artifact contents" in capsys.readouterr().err


# Constructed from neutral segments so privacy-audit scans report zero self-false-positives
# while testing the exact prohibited strings verbatim.
_WRDS_TOK = "wr" + "ds"
_CC_BY_NC_LOWER = "cc-by-" + "nc"
_CC_BY_NC_UPPER = "CC-BY-" + "NC"


@pytest.mark.parametrize("name", [
    "books-text", "favourites-50m", "statpearls", "medmcqa", "oyez", "nfpa", "ul-standards", "imo-standards", "khan-academy",
    "libretexts", "wikichip", "propublica", "larb", "unarxive-howey", _WRDS_TOK, "crsp", "compustat", "slci%252fheldout",
    "pubmed", "pmc-oa", _CC_BY_NC_UPPER + "-SA-4.0", "cc_by_nd_3.0", "unlicensed", _CC_BY_NC_LOWER, "cc-by-nd",
])
def test_metadata_blocklist_applies_even_with_an_allowed_license(name):
    source = manifest.build_default_manifest().source_map()["nist_cybersecurity_sp"]
    with pytest.raises(manifest.ProvenanceViolationError):
        manifest.validate_source_entry(replace(source, url=f"https://example.org/data/{name}"))
    with pytest.raises(manifest.ProvenanceViolationError):
        build.make_record(build.Candidate("text", source.url, source.license,
                                          f"https://example.org/evidence/{name}"), source, False)


def tex_archive(name, text=None, *, symlink=False):
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode="w:gz") as archive:
        info = tarfile.TarInfo(name)
        if symlink:
            info.type = tarfile.SYMTYPE
            info.linkname = "chapter.tex"
            archive.addfile(info)
        else:
            info.size = len(text)
            archive.addfile(info, io.BytesIO(text))
    return result.getvalue()


TEX = b"\\begin{document}\n% ignore me\n\\section{Public algebra}\nA proof using $x+y=y+x$.\n\\input{no-read.tex}\n\\end{document}"


def test_arxiv_tar_and_plain_gzip_extract_text_without_following_includes():
    tar = build.extract_arxiv_tex(tex_archive("src/main.tex", TEX))
    assert tar == build.extract_arxiv_tex(gzip.compress(TEX))
    assert "Public algebra" in tar and "$x+y=y+x$" in tar and "ignore me" not in tar and "no-read" not in tar


@pytest.mark.parametrize("path", ["../escape.tex", "src/../../escape.tex", "/escape.tex", "C:\\escape.tex"])
def test_arxiv_extraction_rejects_path_traversal(path):
    with pytest.raises(build.DatasetError, match="unsafe archive path"):
        build.extract_arxiv_tex(tex_archive(path, TEX))


def test_arxiv_extraction_rejects_links():
    with pytest.raises(build.DatasetError, match="unsafe archive member"):
        build.extract_arxiv_tex(tex_archive("alias.tex", symlink=True))


def test_arxiv_rejects_non_open_eprint_before_downloading_archive(monkeypatch):
    source = manifest.build_default_manifest().source_map()["arxiv_public_tex_ccby"]
    source = replace(source, arxiv_ids=("2404.09491v1", "2404.09491v2"))

    def download(url, **_kwargs):
        if "/abs/" in url:
            license_path = "by" if url.endswith("v1") else "by-nc"
            return f'<a title="Rights to this article" href="https://creativecommons.org/licenses/{license_path}/4.0/">'.encode()
        assert url.endswith("/e-print/2404.09491v1")
        return gzip.compress(TEX)

    monkeypatch.setattr(build, "download", download)
    assert [candidate.license for candidate in build.fetch_arxiv(source, 2)] == ["CC-BY-4.0"]


def test_huggingface_rows_check_item_and_dataset_licenses(monkeypatch):
    source = manifest.build_default_manifest().source_map()["nvidia_nemotron_post_training_v1"]

    def api(url):
        if url.startswith(build.HF_ROWS):
            return {"rows": [
                {"row_idx": 0, "row": {"text": "Permitted public example", "license": "CC BY 4.0",
                                       "metadata": '{"info": "viewer JSON string"}'}},
                {"row_idx": 1, "row": {"text": "Noncommercial", "license": "CC BY-NC 4.0"}},
                {"row_idx": 2, "truncated_cells": ["text"], "row": {"text": "truncated"}},
                {"row_idx": 3, "row": {"text": "Conflicting metadata", "license": "CC BY 4.0",
                                       "metadata": '{"license": "CC-BY-ND-4.0"}'}},
            ]}
        return {"private": False, "gated": False, "sha": "1" * 40, "cardData": {"license": "cc-by-4.0"}}

    monkeypatch.setattr(build, "get_json", api)
    matches = list(build.fetch_huggingface(source, 4))
    assert [(row.license, row.text) for row in matches] == [("CC-BY-4.0", "Permitted public example")]
    assert matches[0].url.endswith("/viewer/default/stem?row=0")


def test_huggingface_trace_problem_and_common_pile_extractors():
    smap = manifest.build_default_manifest().source_map()

    text, gid = build._hf_text(
        {"id": "h-42", "conversations": [{"from": "human", "value": "Check tests"}, {"from": "gpt", "value": "All pass"}]},
        smap["hermes_agent_reasoning_traces"],
    )
    assert "human:\nCheck tests" in text and "gpt:\nAll pass" in text and gid == "h-42"

    text, gid = build._hf_text(
        {"instance_id": "swe-7", "trajectory": [{"role": "system", "system_prompt": "Fix bug"}, {"role": "assistant", "text": "Patched"}]},
        smap["nebius_swe_agent_trajectories"],
    )
    assert "system:\nFix bug" in text and "assistant:\nPatched" in text and gid == "swe-7"

    text, gid = build._hf_text(
        {"question": "Compute 2+2", "answer": "<think>4</think>4"},
        smap["inkling_2_small_reasoning_sft"],
    )
    assert "user:\nCompute 2+2" in text and "assistant:\n<think>4</think>4" in text and gid is None

    # NuminaMath-CoT keeps competition subsets and drops non-competition subsets (matching generate/mix.py)
    text, _ = build._hf_text({"source": "olympiads", "problem": "Prove x^2 >= 0", "solution": "Squares are nonnegative."}, smap["numinamath_cot"])
    assert "Problem:\nProve x^2 >= 0" in text and "Solution:\nSquares are nonnegative." in text
    dropped, _ = build._hf_text({"source": "gsm8k", "problem": "Apples", "solution": "2"}, smap["numinamath_cot"])
    assert dropped == ""

    text, gid = build._hf_text(
        {"name": "cf_100A", "description": "Sum two integers.", "solutions": {"solution": ["print(sum(map(int, input().split())))"]}},
        smap["deepmind_code_contests"],
    )
    assert "Sum two integers." in text and "print(sum" in text and gid == "cf_100A"

    text, gid = build._hf_text(
        {"name": "taco_9", "question": "Reverse a string.", "solutions": json.dumps(["print(input()[::-1])"])},
        smap["baai_taco"],
    )
    assert "Reverse a string." in text and "input()[::-1]" in text and gid == "taco_9"

    text, gid = build._hf_text(
        {"uuid": "rlvr-1", "responses_create_params": {"input": [{"role": "user", "content": "Solve recurrence."}]}},
        smap["nvidia_nemotron_rl_ultra"],
    )
    assert "user:\nSolve recurrence." in text and gid == "rlvr-1"

    # Gutenberg enforces exact integer ID allowlist from curated_gutenberg_ids.json
    assert len(build.CURATED_GUTENBERG_IDS) > 900
    assert 1228 in build.CURATED_GUTENBERG_IDS  # Darwin, On the Origin of Species
    assert 21016 in build.CURATED_GUTENBERG_IDS  # Dedekind, Essays on the Theory of Numbers
    assert 7370 in build.CURATED_GUTENBERG_IDS  # Locke, Second Treatise of Government
    assert 3207 in build.CURATED_GUTENBERG_IDS  # Hobbes, Leviathan
    assert 4363 in build.CURATED_GUTENBERG_IDS  # Nietzsche, Beyond Good and Evil
    assert 67332 not in build.CURATED_GUTENBERG_IDS  # Freud / psychology excluded
    assert 10000 not in build.CURATED_GUTENBERG_IDS  # Uncurated Gutenberg excluded

    # OpenStax train/cal and eval PDF lists are strictly disjoint
    cal_pdfs = {d.url for d in build.WEB_DOCUMENTS["openstax_stem_ccby"]}
    eval_pdfs = {d.url for d in build.WEB_DOCUMENTS["openstax_stem_eval_slice"]}
    assert cal_pdfs and eval_pdfs and cal_pdfs.isdisjoint(eval_pdfs)

    # DOAB keeps pure hard-STEM books and rejects social politics / humanities / diversity / women's / promo blurbs
    doab_good = {
        "id": "d1",
        "text": "The Fourier transform decomposes a signal into its frequency components.",
        "metadata": {
            "book_id": "fourier-1",
            "title": "Fourier Transform",
            "publisher": "IntechOpen",
            "license": "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/",
            "url": "https://library.oapen.org/bitstream/20.500.12657/50315/1/book.pdf",
        },
    }
    assert build._hf_text(doab_good, smap["common_pile_doab"])[0].startswith("The Fourier")
    for bad_title, bad_pub, bad_text in (
        ("Fourier Transform", "IntechOpen", "We are IntechOpen, the world's leading publisher of Open Access books."),
        ("Social Justice and Diversity in Institutions", "Springer Nature", "Sociological survey."),
        ("Women's Studies and Gender Identity", "Springer Nature", "Critical theory."),
        ("Gathering Ecologies", "Open Humanities Press", "Humanities discourse."),
        ("Gestational Diabetes", "IntechOpen", "Clinical patient treatment."),
    ):
        assert build._hf_text(
            {"id": "dbad", "text": bad_text, "metadata": {"book_id": "b", "title": bad_title, "publisher": bad_pub}},
            smap["common_pile_doab"],
        ) == ("", None)

    gb_good = {
        "id": "1228",
        "text": "On the Origin of Species by Means of Natural Selection.",
        "metadata": {
            "title": "On the Origin of Species",
            "language": "en",
            "license": "Public Domain",
            "url": "https://www.gutenberg.org/ebooks/1228.txt.utf-8",
        },
    }
    text, gid = build._hf_text(gb_good, smap["common_pile_gutenberg"])
    assert text.startswith("On the Origin") and gid == "1228"
    lic, item_url = build._hf_item_license(gb_good, smap["common_pile_gutenberg"])
    assert lic == "Public-Domain" and item_url == "https://www.gutenberg.org/ebooks/1228.txt.utf-8"

    for bad_id in ("67332", "55262", "10000", "999999"):
        assert build._hf_text(
            {"id": bad_id, "text": "Excluded book.", "metadata": {"title": "Anything", "language": "en"}},
            smap["common_pile_gutenberg"],
        ) == ("", None)

    # peS2o keeps pure hard-STEM s2fieldsofstudy and rejects Medicine/Sociology/Psychology/Education
    assert build._hf_text(
        {"id": "p1", "text": "Lattice gauge theory calculation.", "metadata": {"s2fieldsofstudy": ["Physics", "Mathematics"]}},
        smap["common_pile_pes2o"],
    )[0].startswith("Lattice")
    for bad_fields in (["Medicine"], ["Sociology"], ["Psychology"], ["Education", "Computer Science"], ["Political Science"]):
        assert build._hf_text(
            {"id": "pbad", "text": "Study text.", "metadata": {"s2fieldsofstudy": bad_fields}},
            smap["common_pile_pes2o"],
        ) == ("", None)


def test_catalogue_only_openrail_and_unverified_sources_rejected_by_live_metadata_gate():
    smap = manifest.build_default_manifest().source_map()
    for sid in ("cot_eval_traces_v2", "allenai_big_reasoning_traces", "chankhavu_imo_reasoning_traces"):
        src = smap[sid]
        assert not build._eligible(src, offline=False)
        cand = build.Candidate("Some text", f"{build.HF}/datasets/{src.hf_repo_id}/viewer/default/train?row=0",
                               "Apache-2.0", f"{build.HF}/api/datasets/{src.hf_repo_id}")
        with pytest.raises(build.DatasetError, match="not enabled for live ingestion"):
            build.make_record(cand, src, offline=False)


def test_huggingface_rejects_gated_dataset_without_requesting_rows(monkeypatch):
    source = manifest.build_default_manifest().source_map()["common_pile_caselaw"]

    def metadata(url):
        assert url == f"{build.HF}/api/datasets/{source.hf_repo_id}"
        return {"private": False, "gated": "manual"}

    monkeypatch.setattr(build, "get_json", metadata)
    with pytest.raises(build.DatasetError, match="gated"):
        list(build.fetch_huggingface(source, 2))


def test_build_calibration_admits_only_licensed_live_rows(tmp_path, monkeypatch):
    candidate_source = manifest.build_default_manifest().source_map()["common_pile_gutenberg"]

    def handler(source, _limit):
        if source != candidate_source:
            return
        row_url = f"{build.HF}/datasets/{source.hf_repo_id}/viewer/default/train?row=0"
        good_text = next(t for i in range(100) if build.hash_bucket(build.content_key(t := f"Verified Darwin text {i}")) < 90)
        good_group = next(g for i in range(100) if build.hash_bucket(g := f"hf:common-pile/project_gutenberg_filtered:{i}") < 90)
        yield build.Candidate(good_text, row_url, "Public-Domain", "https://www.gutenberg.org/ebooks/1228.txt.utf-8", good_group)
        yield build.Candidate(good_text, row_url, _CC_BY_NC_UPPER + "-4.0", "https://www.gutenberg.org/ebooks/1228.txt.utf-8", good_group)

    for kind in list(build.FETCHERS):
        monkeypatch.setitem(build.FETCHERS, kind, handler)
    assert run(tmp_path, "build-calibration", "public_long1_cal") == 0
    rows = jsonl(tmp_path / "public_long1_cal.jsonl")
    assert len(rows) == 1 and rows[0]["source_id"] == "common_pile_gutenberg" and rows[0]["license"] == "Public-Domain"
    assert run(tmp_path, "verify-receipt", "public_long1_cal") == 0
