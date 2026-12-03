#!/usr/bin/env python3
"""Build a 100%-public, zero-overlap, maximally varied 8-pillar native trace prompt queue
for uncapped (`--max-tokens 0`, SSE streaming) HF Router `io-net` (`nvfp4`) / Darkbloom (`nvfp4`)
trace generation toward Synkling 2.1 Mini's 1B-token heal target.

Eight verified 100%-public capability pillars (ZERO Dolly, ZERO Reddit r/WritingPrompts,
ZERO fake customer-service/CLI agent harnesses, ZERO CJK/NSFW/jailbreaks, ZERO Chinese
fill-in-the-blank trivia, ZERO IFEval constraint gimmicks, ZERO private/unlicensed books):

  1. `book_discussion_classics`  (800) — Single-book & cross-book literary/philosophical/
                                         historical discussions grounded in verified excerpts
                                         from unused pinned Standard Ebooks + untouched curated
                                         public-domain Project Gutenberg classics (verified
                                         `curated_gutenberg_ids.json` + pinned LFS shards).
  2. `code_algorithms_python`    (900) — Whitelisted exact-header competitive algorithmic Python
                                         problems from pinned `overnight_mix_v1.jsonl` (boilerplate
                                         & `{reasoning effort: ...}` stripped; `<image>` rejected).
  3. `systems_code_engineering`  (700) — Real code & specification excerpts from 12 pinned local
                                         open-source repos (`WAVE2_REPOS`, strictly excluding
                                         `CODE_REPOS_HELD_ONLY`: curl/llama_cpp/tinygrad), with
                                         independent Git blob SHA-1 recomputation over returned bytes.
  4. `formal_lean4_proofs`       (250) — Whitelisted Lean 4 / Mathlib theorem-proving tasks +
                                         pinned local `lean4` repo proof/tactic excerpts.
  5. `olympiad_math_proofs`      (800) — Clean Olympiad & PhD proof mathematics from pinned
                                         `prompt_OpenThoughts-114k`, whitelisted `nemotron_rlvr1/2`
                                         competition math, and pinned `TIGER-Lab/WebInstruct-verified`
                                         `PhD / Mathematics` (zero MCQ/fill-in-blank/leaked answers).
  6. `hard_stem_sciences`        (650) — Pinned `TIGER-Lab/WebInstruct-verified` (`Apache-2.0`)
                                         open-ended PhD & University Physics, Chemistry, Biology,
                                         Computer Science, Economics, and Engineering (balanced across
                                         all 6 disciplines; zero MCQ/Boolean/`{eq}`/diagram refs).
  7. `scientific_papers_arxiv`   (400) — Pinned LFS shards of `common-pile/arxiv_papers_filtered`
                                         hard-STEM CC-BY-4.0 / CC-BY-3.0 / CC0-1.0 / Public Domain
                                         Mark papers, across 5 derivation/critique/ablation tasks.
  8. `protocols_rfcs_security`   (300) — Pinned landmark IETF RFCs (102 SHA-256-pinned files in
                                         `_cache_v2/rfcs`), pinned NIST SP 800-series markdown docs
                                         (`_cache_v2/nist_firecrawl`), and explicitly Public-Domain/CC0
                                         Python PEPs (rejecting OPL/unspecified PEPs).

Strict invariants:
  - Upfront validation of every hardcoded 64-hex SHA-256 pin before any I/O.
  - Single-read `O_NOFOLLOW` `dir_fd` verification of pinned `public_long1_v3` `SHA256SUMS`
    (exact file SHA-256 + strict line parsing) + 4 payload files + 3 tokenizer/template artifacts.
  - Byte-exact SHA-256 verification of every downloaded shard (`WebInstruct`, Gutenberg, arXiv)
    before decompressing/parsing, and independent Git blob SHA-1 recomputation over returned bytes.
  - Exact stride-1 32-gram decontamination on FULL rendered chat-template `prompt_ids`.
  - Durable round-trip exclusions: persists `orig_id`, `raw_prompt_sha256`, and `source_keys`
    on every output row; extracts ALL IDs, hashes, decoded `prompt_token_ids` user turns, and
    individual book/arXiv IDs (including legacy multi-doc bundles) fail-closed.
  - Full-row secret screening (including PEM private keys) over serialized JSON before publication.
  - Atomic `dir_fd` publication of queue JSONL + digest-bound receipt JSON + optional manifest JSON.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import gzip
import hashlib
import html
import io
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

POSTTRAIN_DIR = Path(__file__).resolve().parent
TRELLIS_DIR = POSTTRAIN_DIR / "trellis"
for _p in (str(POSTTRAIN_DIR), str(TRELLIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_darkbloom_recovery_queues import _atomic_write_bytes_dirfd, _reject_json_constant  # noqa: E402
from build_hf_ionet_proven_queue import (  # noqa: E402
    ALLOWED_OVERNIGHT_ROW_KEYS,
    CONTENT_TEXT_TOKEN_ID,
    DEFAULT_OVERNIGHT_QUEUE,
    END_MESSAGE_TOKEN_ID,
    MESSAGE_USER_TOKEN_ID,
    PINNED_OVERNIGHT_SHA256,
    PROMPT_HAZARD_RE,
    _ApprovedHFRedirectHandler,
    _http_fetch_verified,
    _is_approved_hf_https_url,
    _norm_prompt_sha,
    _render_user_prompt_ids_verified,
    _wire_body_len_hf_ionet,
)
from build_openrouter_wave2_queues import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_CURATED_GUTENBERG,
    DEFAULT_HELD_DIR,
    DEFAULT_MODEL_DIR,
    EXPECTED_V3_SHAS,
    HELD_ONLY_REPO_NAMES,
    PINNED_ARXIV_DATASET,
    PINNED_ARXIV_REV,
    PINNED_GUTENBERG_DATASET,
    PINNED_GUTENBERG_REV,
    WAVE2_REPOS,
    _assert_no_symlinks,
    _extract_arxiv_title_strict,
    _verify_git_repo_strict,
)
from curate_public_v3 import (  # noqa: E402
    EVAL_CONTAMINATION_RE,
    HARD_STEM_TITLE_RE,
    NON_STEM_BLOCK_RE,
    STANDARD_EBOOKS_GUTENBERG_IDS,
    STANDARD_EBOOKS_REPOS,
    clean_gutenberg_text,
    clean_rfc_text,
    strip_leading_license_header,
)
from generate_openrouter_traces import (  # noqa: E402
    HARD_MAX_WIRE_BODY_BYTES,
    _contains_secret,
)
from pack_openrouter_traces import (  # noqa: E402
    _build_decontam_from_verified_bytes,
    _open_dir_nofollow,
    _paths_overlap_either_direction,
    _read_regular_file_bytes,
    _read_regular_file_bytes_dirfd,
    _validate_id_list,
)

os.umask(0o077)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")

# Exact SHA-256 of `public_long1_v3/SHA256SUMS` and `curated_gutenberg_ids.json`
EXPECTED_V3_SHA256SUMS_SHA = "6bdad7a36bc6b7a8ccd00e21848691b3514a7f18a8de1c37fa35abb0675f448d"
PINNED_CURATED_GUTENBERG_SHA256 = "be901a1c87141c877e0b4e456b64b9dd9528e0806f874ee91485d9fe49451665"

# Pinned TIGER-Lab/WebInstruct-verified (Apache-2.0, verified 2026-12-02)
WEBINSTRUCT_REV = "3e8a350b3a935d68fe70bdf379692500abc9ff51"
WEBINSTRUCT_URL = (
    f"https://huggingface.co/datasets/TIGER-Lab/WebInstruct-verified/resolve/"
    f"{WEBINSTRUCT_REV}/data/train-00000-of-00001.parquet"
)
PINNED_WEBINSTRUCT_SHA256 = "e55a8e985e18e378e4cee9059442e94ed3e8d0f6280c4b3c6e0b2231982fc975"

# Pinned HF LFS SHA-256 digests for `common-pile/project_gutenberg_filtered@3cdf6879c807...`
PINNED_GUTENBERG_SHARDS: list[tuple[str, str, int]] = [
    ("project_gutenberg-dolma-0000.json.gz", "f7e3716e1e2be607a044920ffec69d1395598cca178d4ccbbd343f206b31effb", 570_083_371),
    ("project_gutenberg-dolma-0001.json.gz", "a38ccf7cb3851664f1c3ab256deac7ebd5597fffd90e15afff3e5e5a252e411c", 534_131_601),
    ("project_gutenberg-dolma-0002.json.gz", "9ab16dff51716f6b533ce18b84145b3244aa2c516ac22559fef413dbac81c8d3", 543_569_462),
    ("project_gutenberg-dolma-0003.json.gz", "b06aecef29b9277fd58008a7c16821eac3bf113fdc0faa8848d3925aab9127e0", 496_881_642),
    ("project_gutenberg-dolma-0004.json.gz", "d4a0b9c604418fe576a5a30085f92190624e511690a988622896e841c654452f", 549_968_557),
    ("project_gutenberg-dolma-0005.json.gz", "8221e942681103e0448ced869b7df6cf5b954df6647cc5372d5b6640a62a0223", 515_566_907),
    ("project_gutenberg-dolma-0006.json.gz", "a5ac0ad04cbe654d6a1786bddb9e381fce68b98268f70c5b70008c287942695d", 552_605_101),
    ("project_gutenberg-dolma-0007.json.gz", "09c5d91204d18f15986a4d0b0166eaabac6933fcb426931c70df1d299ba8a303", 527_124_662),
    ("project_gutenberg-dolma-0008.json.gz", "0ece6ee86ab76a668ab3a261eb5ce276fc2e91014b193bdcd0dbd672d14cb214", 479_948_082),
    ("project_gutenberg-dolma-0009.json.gz", "6cc380a1277c74f55cac3d6691414a585456f82fa731c93a25f6ffbe358daf9d", 500_119_525),
    ("project_gutenberg-dolma-0010.json.gz", "2f5a9196542fb4567e6f43788b0828042e32f715b8fa6fc9d3273f0ddfaf89da", 501_915_266),
    ("project_gutenberg-dolma-0011.json.gz", "9dd947db19f52270f715638491d7249c1e5c3f9c0315e225d9f0ecff4d59899f", 490_609_105),
    ("project_gutenberg-dolma-0012.json.gz", "e64eb3881a43878a54b1fc8fcc43a0694248c8dfa5caa47372dd3e47124dfa46", 485_993_716),
    ("project_gutenberg-dolma-0013.json.gz", "78b3afadfaad8a396c302df39edf0ef1519604532cfa9c44377d306bcdd8b250", 517_223_414),
    ("project_gutenberg-dolma-0014.json.gz", "bdcb5e7e0e48d42489949fe2492b765c71d4eae1e1cd6de34cddfb1b4360b3ee", 362_929_669),
]

# Pinned HF LFS SHA-256 digests for `common-pile/arxiv_papers_filtered@033cf7f53f9b...`
PINNED_ARXIV_SHARDS_VERIFIED: list[tuple[str, str, int]] = [
    ("arxiv-papers-0000.json.gz", "8fcc333282a73f08e870b91d685957e43dae49746621d4183ca1ecc56595cc7f", 807_211_839),
    ("arxiv-papers-0001.json.gz", "adc639bd7fec51e92b9a00d6047fd0ef370375860a1d517eff5482d0d17b0be3", 825_104_906),
    ("arxiv-papers-0002.json.gz", "111b0cd16ff4110fff6995a3b8e98f8a1d82f16894ea699796133fef5c2fb198", 836_455_630),
    ("arxiv-papers-0003.json.gz", "adaff24434e6468094b17daf6b0368f77741d01329d9c8877cbce15459a72392", 834_877_687),
    ("arxiv-papers-0004.json.gz", "8f9e9006a5a8c1f1c2beb391ccd313bcd457f047e6e250de083f1f47e8c13857", 840_154_089),
    ("arxiv-papers-0005.json.gz", "f54481c7318b01aa8e459d1da519d839ed2af694fd9a2c33b86d3b8be63e7470", 842_526_499),
    ("arxiv-papers-0006.json.gz", "60dbfe42596e6255eb2e54566c715c2ebddb77df0d6030154a293f570d933f32", 840_230_674),
    ("arxiv-papers-0007.json.gz", "3c930859c88959b37519b77f597da9ccbb5bb2825bba1458d216f9ec5c94a90c", 210_893_770),
]

# Strict arXiv license allowlist (CC-BY-4.0 / CC-BY-3.0 / CC0-1.0 / Public Domain Mark ONLY — NO BY-SA/NC/ND!)
STRICT_ARXIV_OPEN_LICENSES: frozenset[str] = frozenset({
    "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/",
    "Creative Commons - Attribution - https://creativecommons.org/licenses/by/3.0/",
    "Creative Commons Zero - Public Domain - https://creativecommons.org/publicdomain/zero/1.0/",
    "Creative Commons Public Domain Mark - https://creativecommons.org/publicdomain/mark/1.0/",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC0-1.0",
})

# Pinned local NIST SP 800-series markdown documents in `_cache_v2/nist_firecrawl/` (US Gov Public Domain)
PINNED_NIST_SHAS: dict[str, str] = {
    "nist_ai_rmf_1_0.md": "55f273e8a9884996bb5f1ce68bf6d6fddd6b09b2c634711544fb69fa334abbb2",
    "nist_csf_2_0.md": "fd9131335ebc227648d67861583058a30a6a880c795334e3418e8660e2a753ba",
    "nist_sp800_190_containers.md": "677dd292c42832b4bd5d79896723770a7f082b81616193a07590636976094490",
    "nist_sp800_207_zta.md": "dc93dd52b7817345cb209524395c60d718cf5dfde268cf1993e0d0c5ff4d4fdc",
    "nist_sp800_218_ssdf.md": "fa84b6f8d1561cf5bc341bfe8c39e9321fc25f5835f62d98a4121293b0092a99",
    "nist_sp800_63a_enroll.md": "6e5267d3619bbb14a4df407620a294c46fa271159fe05c20cb434598d6dd5f09",
    "nist_sp800_63b_auth.md": "2c7110b884b080459cc0355be4738afa881d9defb20e7c7c1939e010b2d9567d",
    "nist_sp800_63c_fed.md": "1212b36c0456ae2e6e2fa3594d01b8b2cabbf9e1adeaf5552d6b339bdcc4cd0d",
}

# Pinned 102 cached landmark IETF RFCs in `_cache_v2/rfcs/` (exact SHA-256 verified before parsing)
PINNED_RFC_SHAS: dict[str, str] = {
    "rfc1034.txt": "a3320f2a8b148f74a613597ce6c6fbf5607c07e351a2817dfa4337fce7549f7f",
    "rfc1035.txt": "b4a37958b99a742b016bc8ff8af15c9496e59ef8ce37e7858f792352c74d72dc",
    "rfc1122.txt": "33e80b1439452c5bc8afa3ee81280e5898dc7021eef27b6a387fb36eb5e8b23e",
    "rfc1321.txt": "461b8261adc50fd7d49228dda1671649e1f2ccdcb1f6d92dd014854bfa4484fd",
    "rfc1661.txt": "70e2ddc9710b0439723697eba79747d13ea69b4ad1504df27ea6904adf243c0a",
    "rfc1918.txt": "ec25bdc4e64c1b1323a561921129dbbfdb56a39d59282c08250999db6a55a426",
    "rfc1950.txt": "f152ce72a609648e74d797d58e053a6075119cf1d0da657d8e959bcb52794b6e",
    "rfc1951.txt": "8e40e883b955a2e8bfe6b14037efca302cdc2a292c88bb2dd5fb4cb0a655b20e",
    "rfc1952.txt": "1db6d022c70767ea64d0f4b7795861b805e1dfcb468c1907bbec2943cb9a57c1",
    "rfc2104.txt": "798abd1560ffa53d175324403e4b4791b211223f4c6b07a51755bba47743d24e",
    "rfc2119.txt": "0b837dbb65068402f49388f29fbaf274e6846bfa02df711671ed15906f7f6f90",
    "rfc2131.txt": "4375ac4b68cfe393cb09ce69dd0bda80441e32642c096e55c6e009add51ab4da",
    "rfc2181.txt": "241dc79a21fd3b53389e4dd5c3a1f3d57efca7ff97a95d6ab8359eb5f85b1675",
    "rfc2328.txt": "11c75b2b2388486a885086e2ba72932e209c4b87d299ef222cdbef28a917dfd5",
    "rfc2460.txt": "d535a6c4b539d07b111d5dc605dc3ad38556f7f1c46fcd438808d533ef42220b",
    "rfc2549.txt": "afac5b53e153536c027f03df9687a960a5303c1f51696beebff4e71e504a03ff",
    "rfc2616.txt": "bd95e1d5bd7ccd53c0465828844983e42bc4d7bbf5f55f8948b9bbf76860eb37",
    "rfc2818.txt": "a20d0fe546343b437f4210626363ebdc8e4f3caa353886aadd37a7be4dc97845",
    "rfc2821.txt": "2e5c3c8587ec40b70738ce54e5b582214de943e1015714dd692a5a2cbde8b4df",
    "rfc2822.txt": "532bcb19f57c4ac8595ec53dd19c935e05e531deb90b596e4b30a43b0dedddf1",
    "rfc3161.txt": "165817c5dfc232fb8a8465a8b64461256cfb6dcd99b61228920365863ee175fa",
    "rfc3261.txt": "29834a0dfae2d231db84633eff61b9e3cd2f18212c8b1a819e434f25470e4f9a",
    "rfc3339.txt": "1618ff5be9192248d331e48b9cb4ed1671581af869fcd1039509a6a623c40b8f",
    "rfc3492.txt": "b9cc668ccabce2954ba131486952f59775ca23876906d63e700c101726e8d6c3",
    "rfc3550.txt": "89446b75cccf1fba53bdd3d4c2fee12cc68aaf05d6d8426d4cfcecd0f3c19642",
    "rfc3629.txt": "7656b19a0b74c27b15ae2dc78395538ecfefa0dd4f405d261aafcd5cf77472d2",
    "rfc3986.txt": "035629fc0039360b825da6b41f3e9d036bfd9336254cd8ee125695ef21ee847a",
    "rfc4033.txt": "948093ca7800edb60baf0fa171c95797d9fc2ecbcec456e650f408532e75578d",
    "rfc4034.txt": "2fb9c939d96ad86c2eedca268561a121ee0df5f1383aeb84440ff1f44a250147",
    "rfc4035.txt": "b6400819a719a0e20c5f344624b7d806793dd55dd347705ddfdfe3a171d905cd",
    "rfc4120.txt": "cd58bb70bdec645071a0d55f8a3131bcc20d4b39bc79542909e781e7fe01af3b",
    "rfc4122.txt": "10093fcec310c344797079abd762166c666bba39285b6ec64bf1e1d320723ac2",
    "rfc4251.txt": "895e6fd8c057e35cceb28a2cbc612895a0ad987bb92d717b9a7329d8763705d3",
    "rfc4252.txt": "9b0aa60d289a58ca7a555c3a058639b9c1f31cd2dbf87031770909df24f8beb9",
    "rfc4253.txt": "970aaaa2f8ed47c8f1c7951f8219fe28e7a1630b0df8b367d7b4954cdeebb267",
    "rfc4254.txt": "53625e4f2f289babe88837cd6a3d6d12c8f1458a9d1d87c6cba293cad55f2d8d",
    "rfc4271.txt": "56e16ded78ee5ff9d46e5483722cd32a56281c97b25ab9d19b7b5933d5b5a672",
    "rfc4291.txt": "56a038635ca4e99d7043195ce025bba3c77b81f20c55b3d6f731897c5bdac27a",
    "rfc4301.txt": "2e2b3e1f6458d2c3e9249d9348cf9da7b39a64504b802c58239641ae94e7acdb",
    "rfc4303.txt": "51d1933abab6a35a3f439878dc905729751547c9ad908a20cfff45260d935780",
    "rfc4648.txt": "0e5a22f477ffa36b37f5ee5c83d8fea453cf9ede8aa26c78bfc9356787ddf666",
    "rfc4861.txt": "6970d91baf503c38c0c18fc942291f5795149ba9a7a3b0c426affd57fcafa244",
    "rfc4862.txt": "c982002bc3cd37e9c28bcd07123c61586eed1bbcfe8af029b9bc9d7a38d9c6e3",
    "rfc5234.txt": "c135a289904da27f26890eccbe237efdca35770ad339ab589faf153733593885",
    "rfc5246.txt": "f05262ac8a2d74d5fb0a90471083118294cd62e38517e3997025bc699eb69fe3",
    "rfc5280.txt": "a810fadbb22ce6aa920098678cda6d283f45514934bd58b245eca4160922858f",
    "rfc5321.txt": "e78912c22c0bb3fd7b6c4dc2ce38af05e24db864e2290007ca396328187f441e",
    "rfc5322.txt": "b18d0235845d8bd43325112fe9b563289baa76a4fa0957658664eb05dd3cd5f9",
    "rfc5849.txt": "6cd4c1ed62e9c03fe6eafe02ab73faa7eb848f7053170f5564cbd344d8056264",
    "rfc5869.txt": "32b8dce73beca4938da4452d5528f067208499c2c14050173a3e13b4d456956f",
    "rfc6234.txt": "28ef09e888f56ba01ca2b28cf1e439214a70267b1a65c15d1ab0a423a26ea4e5",
    "rfc6265.txt": "4f32b5554672a676e00ee7dcf9f6508fe0ea41b7c34ecceb1883cc6055da150c",
    "rfc6455.txt": "e294bab0a93e69ba484135f55182af6454cceaa3fcb6e9b3b1b04d45eec040a9",
    "rfc6749.txt": "0d5d1cb2c2e573d90d85d783a3bc70e1695827a7e6f9f4fbb4f2c42c846b3fc0",
    "rfc6750.txt": "8e41a2b31f0470180b4c6694530ec53cc407f09d244299ca951960e46b85f9dd",
    "rfc7230.txt": "af7dbf87d654291b00bf032f54b1137969d5592383665d1c7464de72d32ef146",
    "rfc7231.txt": "69704ee89b5c8ee1938d7d5ba9cb01a7f97bad83021df7d0484aee139e35d1bd",
    "rfc7232.txt": "d053d71f5c1ba18195a86995b0821772e5743e673b8a25e8ae69ad489a29e356",
    "rfc7233.txt": "edc89f2b80d31dc881b32449cf0509d876ef5456818013d7916e7099500efb2c",
    "rfc7234.txt": "8c70749f24efca5b7150ad4540c3bb817ec4b59417d05d890d79992e21575689",
    "rfc7235.txt": "436ae135a7bb3a221cae2fe607bf518abf5e27bb8e0230d19d01c4853ff5b3fe",
    "rfc7296.txt": "3ecaeefa838f37eb13ad322119ec992d1083b45e610b89d53a1bf2dbacc3c3ac",
    "rfc7323.txt": "bfb59a6ba878daa9e4b57f1c0ae43cadfe9fdd508919daf3f30eb44d2b1f47be",
    "rfc7515.txt": "4741b5ab7587e7accff34c49087d5395de668955db41c5e8851a5732b4d2127a",
    "rfc7516.txt": "b1b7d99bbef77b00a78e1f7d297133fc1ff2f9c3a4fb04bf5694beac261c4be9",
    "rfc7517.txt": "ff0a639645c9b502ce4c701ff6d169442b3950293c47401d953f025047c07599",
    "rfc7518.txt": "b1df8cf864192af391c9b62e3557e78f9a0d4e96bf8d389cd869d96657e278ca",
    "rfc7519.txt": "99c650c00b64db52dd2b4476583dd49f4a8476291ce98d42583502d30e61f9be",
    "rfc7540.txt": "1cbefdfb80143f2a58580b33960c90869a946fc946aa56f683016a602f80aef6",
    "rfc7541.txt": "458dd6e8dff2bfc68f02050f867bcda1f68f7cfadff7efdc9d756539782c88e1",
    "rfc768.txt": "0e29960219c9b9f1f6fbb5ab491a37361f2a5250605f2f24ab2ad3d62675080b",
    "rfc7693.txt": "929f6ea6227c24c8c55cb11845aa481258cb5c7cd7367c72e94aecea4354ff88",
    "rfc7748.txt": "3ceacdf66cd75f4323222fd3e558b21064a609fa0923b47fa027d5d54870ec43",
    "rfc791.txt": "4488bfdbbb8a55e1eb0245436cfafd88697a77426ff1ff440a065d8f4f193dd8",
    "rfc792.txt": "3c71e04a6ed8a6998c58d4e7c49718d5a592a4370350ae0b1664dc5d4bde1103",
    "rfc793.txt": "2fea3053395292148385d6f72be1a7d6e428c625a8cf81c2f94d0917d6e719a3",
    "rfc7932.txt": "f2604fbba8fa5fa88ff9a4cff2fb1bb870b66f2c9ca3538e006ca60397803355",
    "rfc8032.txt": "3248d215387bfa4c405b3a6a9ca96dce7979316392384d3f0a63801d71dc0872",
    "rfc8200.txt": "6151eaa22aac80a188f5416be5d2d4a3150f3eb9c536a3fd49f77d0e39f8da76",
    "rfc8259.txt": "a8ae5fb32c7f7bad870075cdbbf475a0c375bb81be25577071c7a9acadfed397",
    "rfc826.txt": "9b89360a9281f538eb7b8dc4c690f96b84daf911e22bbc5f995bbfa1ba404888",
    "rfc8439.txt": "a531f5b97c06c7bfcd95e293373df23e1ff0df4e7e461ff17f8720a1796c405e",
    "rfc8446.txt": "df22a5ccfe99e212c4aaa76e31c602bfc4879d46f836bbc03da82d70ff5989d8",
    "rfc8484.txt": "b031925752b203f929c4e3228cd969300211f67792e27c8efde996812812a6c0",
    "rfc8615.txt": "f054a0ce00caaae4ed3bec1ad5853933e3c01ce59f543274f897d9461f04046d",
    "rfc8878.txt": "251fbfea83b2e76669001f38b99fa2f0eb313e97b79bb38d5c2fef3ac69885c2",
    "rfc8949.txt": "0aeb2f896d1f13dea8f46d498d29ebfc0cb091be7bcf2519b23e24414e00d87f",
    "rfc9000.txt": "344ac3369baa93b2c9684340dfdcb7c93b7df52b925389c5410b375796daa069",
    "rfc9001.txt": "07fad676c38cc2a7eb80f544d6e1208a10f072285d31bec1b7fadb601e6ebbd5",
    "rfc9002.txt": "7109f011e4a083eb60572246e5dfffa819bd77211df62e0ee0193240fc76e1b9",
    "rfc9110.txt": "5ef9055b22daaf5fa358588d2eb106ff6d804966e154844ce49a3e7353c81e15",
    "rfc9111.txt": "c76da956206a65565294da746a234ea7f74fede26cbf914e7c7b0de8e1175e09",
    "rfc9112.txt": "64fef9a39f11f6319bf962664edcb1fdaf0fed1bd0cd32bac4b840fd2d659981",
    "rfc9113.txt": "e30fd0e92964b16250c375070ad8c18b29ad93cd6133b6bc195b112bc2d5eafb",
    "rfc9114.txt": "d23e530276233ebba176f671ecee22e1ab67c3cb9170dbf56141cd149cb97c3d",
    "rfc9180.txt": "fceb71889a14ff463814f09e8a1427be0c171d5e8c30f1824a672db9b26e5b33",
    "rfc9204.txt": "c6e8865541b49686b6d3ea4ea82966cfe9009760aa4fabade8858322d64282b7",
    "rfc9293.txt": "7205724738beb6b9381ae380e094b35ab90cd2f8a0551c9cbe60b29a445c7788",
    "rfc9300.txt": "3f43f0b57d1de8c83f14b3be0a95db883aafabae1fc8e90ed0e0d2cef806b2f3",
    "rfc9420.txt": "a8609529d0c6d513b23331b802886ef4a32f90bea99dc03f431eabd99c8df5e6",
    "rfc9457.txt": "4c6b889c0c6bee1c21e2a8eeb6e2a85543b3fdbaf5a419d11363a6e5a6600e77",
    "rfc9562.txt": "87aa18881c60d6468f3720e62a3ef0178e92df337c7066bae11635cd74dbd5e3",
}

# Exact verified Nemotron competitive Python header (1,793/1,793 match in overnight_mix_v1.jsonl)
NEMOTRON_PY_HEADER = (
    "You are a helpful and harmless assistant. You should think step-by-step before responding "
    "to the instruction below.\n\nPlease use python programming language only.\n\n"
    "You must use ```python for just the final solution code block with the following format:\n"
    "```python\n# Your code here\n```\n\n"
)
NEMOTRON_PY_TAIL_RE = re.compile(r"\s*\{reasoning\s+effort\s*:[^}]*\}\s*$", re.I)
NEMOTRON_LEAN4_PREFIX = "Complete the following Lean 4 code:"
NEMOTRON_MATH_PREFIX = "Solve the following math problem. Make sure to put the answer (and only answer) inside \\boxed{}."
OPENTHOUGHTS_BOXED_PREFIX = "Return your final response within \\boxed{}."

# Strict anti-junk & missing-modality filters
CJK_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
FILL_BLANK_RE = re.compile(
    r"(?:_{4,}|\(\s{3,}\)|\\underline\{\s*\}|\bfill\s+in\s+the\s+blanks?\b|\bfill-in-the-blank\b|"
    r"[\"\u201c']\s*(?:\\?\()?\s*[<>=\u2264\u2265]\s*(?:\\?\))?\s*[\"\u201d'])",
    re.I,
)
MCQ_OR_BOOL_RE = re.compile(
    r"(?:\bA[\.\):]\s.{1,160}\bB[\.\):]\s|(?:^|\n)\s*\([A-D]\)\s.{1,160}\([B-D]\)\s|"
    r"\([A-D]\)\s*,\s*\([B-D]\)|\b(?:true\s+or\s+false|answer\s+yes\s+or\s+no|yes\s+or\s+no\s*[?.]|"
    r"which\s+of\s+the\s+following|choose\s+the\s+correct|"
    r"select\s+the\s+correct|select\s+all\s+that\s+apply|multiple\s+choice)\b|"
    r"\b1\)\s.{1,120}\b2\)\s)",
    re.I | re.S,
)
MISSING_MODALITY_RE = re.compile(
    r"(?:<\s*/?\s*image\b|<\s*img\b|\{eq\}|\{/eq\}|\[img|\!\[[^\]]*\]\([^)]+\)|"
    r"\bshown\s+(?:below|above|in\s+the\s+(?:diagram|figure|graph|table|picture))\b|"
    r"\bsee\s+(?:figure|diagram|table)\s+\d|\bfigure\s+\d+\b|\bdiagram\s+below\b|"
    r"\bin\s+the\s+(?:accompanying|attached|given|following)\s+(?:figure|diagram|graph|drawing|picture)\b|"
    r"\bshaded\s+(?:region|area|triangle|square|circle|part|figure|portion)\b|"
    r"\b(?:triangle|figure|diagram|graph|picture|shape)\s+on\s+the\s+(?:right|left)\b|"
    r"\bphotograph\b|\bimage\s+below\b)",
    re.I,
)
JUNK_PROMPT_RE = re.compile(
    r"(?:\bsocial\s+media\s+post\b|\btweet\b|\blinkedin\s+post\b|\binstagram\b|\bfacebook\s+post\b|"
    r"\btiktok\b|\bpress\s+release\b|\bmarketing\s+copy\b|\bignore\s+previous\s+instructions\b|"
    r"\byou\s+are\s+a\s+customer\s+service\s+agent\b|<policy>|\byou\s+are\s+opencode\b|"
    r"\byou\s+are\s+openhands\b|\{problem\}|\{question\}|\{context\}|\\boxed\{\[IDK\]\}|"
    r"\banswer\s+with\s+just\s+the\s+answer\b|\bcentral\s+committee\s+of\s+the\s+party\b|"
    r"\byuan\b|\bprimary\s+school\b|\bgrade\s+[1-6]\b|\{reasoning\s+effort\s*:)",
    re.I,
)
LEAKED_BOXED_RE = re.compile(r"\\boxed\{[^}]+\}")

# Extended full-row secret screening (PEM keys, AWS, GitHub, HF, OpenRouter, OpenAI, Slack)
EXTRA_SECRET_RE = re.compile(
    r"(?:-----BEGIN\s+[A-Z0-9 ]*PRIVATE\s+KEY-----|"
    r"\bAKIA[0-9A-Z]{16}\b|"
    r"\bgh[pousr]_[A-Za-z0-9]{30,}\b|"
    r"\bhf_[A-Za-z0-9]{25,}\b|"
    r"\bsk-or-v1-[0-9a-f]{32,}\b|"
    r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{30,}\b|"
    r"\bxox[baprs]-[A-Za-z0-9\-]{20,}\b)",
)

# Source-member extraction regexes (strictly single-line headers — `[ \t]` only, never cross newlines!)
GUTENBERG_ID_RE = re.compile(r"\bgutenberg:(\d+)\b", re.I)
SE_NAME_RE = re.compile(r"\bstandardebooks:(se_[a-z0-9_]+)\b", re.I)
ARXIV_ID_RE = re.compile(r"\barxiv:((?:\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[a-z\-]+)?/\d{7}))(?:v\d+)?\b", re.I)
BUNDLE_HEADER_CANDIDATE_RE = re.compile(
    r"^(?:#+[ \t]*(?:Source[ \t]+Paper|Classic[ \t]+Text|Paper[ \t]+Excerpt|Excerpt[ \t]+[AB])\b[^\n]*|"
    r"===[ \t]*(?:BOOK|PAPER|ARXIV)\b[^\n]*)$",
    re.I | re.M,
)
LEGACY_BUNDLE_HINT_RE = re.compile(r"(?:mid_paper_bundle|multi_paper_dossier|unwrapped_multi_book)", re.I)

DEFAULT_BUCKET_QUOTAS: dict[str, int] = {
    "book_discussion_classics": 800,
    "code_algorithms_python": 900,
    "systems_code_engineering": 700,
    "formal_lean4_proofs": 250,
    "olympiad_math_proofs": 800,
    "hard_stem_sciences": 650,
    "scientific_papers_arxiv": 400,
    "protocols_rfcs_security": 300,
}

# Varied concise (<22 tok) task instructions so shared framing NEVER triggers a 32-gram overlap!
BOOK_SINGLE_TASKS: list[str] = [
    "Discuss the central tension and prose rhythm in this excerpt, quoting brief phrases faithfully.",
    "Write a close-reading essay on the narrator's voice, subtext, and turning points here.",
    "Reconstruct the author's main argument here, then press its strongest objection fairly.",
    "Write a brief Socratic dialogue between two sharp readers debating the core dilemma in this passage.",
    "Examine the character psychology and dramatic irony in this scene, grounded in specific lines.",
    "Analyze what this passage takes for granted historically and where its sharpest insight lies.",
    "Dissect the prose craft here—sentence cadence, concrete detail, and pacing—without clichés.",
    "Write a critical review note on this excerpt: what still holds up and what feels strained?",
]
BOOK_COMPARE_TASKS: list[str] = [
    "Compare how these two authors handle authority, agency, and tone across both excerpts.",
    "Put these two passages in conversation: where do their premises collide, and what illuminates both?",
    "Contrast the prose style, rhythm, and moral framing of these two excerpts directly.",
]

PY_CODE_FRAMINGS: list[str] = [
    "Solve this algorithmic problem in Python 3 with complexity analysis:",
    "Design an optimal Python 3 solution for this problem and verify edge cases:",
    "Reason through the algorithm and invariants, then write the final Python 3 solution:",
    "Give a clear algorithmic derivation and complete Python 3 implementation:",
]

SYSTEMS_CODE_TASKS: list[str] = [
    "Audit this source excerpt for edge cases, concurrency hazards, and memory/type invariants:",
    "Walk through the control flow, data structures, and failure semantics in this code:",
    "Analyze the performance hot path, cache locality, and algorithmic bottlenecks here:",
    "Specify the exact invariants this module relies on and design targeted regression tests:",
    "Critique this implementation's design tradeoffs and sketch a minimal hardening refactor:",
    "Explain how this mechanism interacts with the runtime, OS, or compiler backend:",
]

LEAN4_EXCERPT_TASKS: list[str] = [
    "Explain the formal definitions, proof strategy, and key invariants in this Lean 4 module:",
    "Walk through the type signatures, tactic mechanics, and corner cases in this Lean 4 file:",
    "Analyze how this Lean 4 component structures proofs or elaboration, noting subtle edge cases:",
]

ARXIV_PAPER_TASKS: list[str] = [
    "Walk through the core mathematical derivation here and check every assumption:",
    "Critique the methodology, hidden assumptions, and scaling limits in this paper excerpt:",
    "Design a clean ablation and replication protocol to stress-test the claims here:",
    "Explain the key mechanism and equations here clearly to a graduate specialist:",
    "Synthesize the results and write a concise LaTeX/booktabs comparison summary of the claims:",
]

PROTO_SEC_TASKS: list[str] = [
    "Extract the normative state machine, edge cases, and failure modes from this specification:",
    "Threat-model this protocol or security control excerpt: what attacks does it stop vs miss?",
    "Design concrete conformance test vectors and negative boundary tests for this spec:",
    "Explain the cryptographic, operational, or interoperability invariants required here:",
    "Summarize the implementation pitfalls and hardening checklist implied by this text:",
]

SYSTEMS_REPO_NAMES: tuple[str, ...] = (
    "cpython",
    "linux",
    "llvm",
    "numpy",
    "postgresql",
    "pytorch",
    "sglang",
    "sqlite",
    "tokio",
    "triton",
    "vllm",
    "rust_reference",
)

WEBINSTRUCT_STEM_DISCIPLINES: tuple[str, ...] = (
    "Physics",
    "Chemistry",
    "Economics",
    "Computer Science",
    "Biology",
    "Engineering",
)
WEBINSTRUCT_MIN_PER_DISCIPLINE = 35
MAX_SHARD_DOWNLOAD_BYTES = 1_100_000_000


def _validate_all_pins() -> None:
    """Fail-closed upfront validation of every hardcoded SHA-256 constant before any I/O."""
    singles = {
        "EXPECTED_V3_SHA256SUMS_SHA": EXPECTED_V3_SHA256SUMS_SHA,
        "PINNED_CURATED_GUTENBERG_SHA256": PINNED_CURATED_GUTENBERG_SHA256,
        "PINNED_OVERNIGHT_SHA256": PINNED_OVERNIGHT_SHA256,
        "PINNED_WEBINSTRUCT_SHA256": PINNED_WEBINSTRUCT_SHA256,
    }
    for name, val in singles.items():
        if not HEX64_RE.fullmatch(val):
            raise ValueError(f"Malformed SHA-256 pin {name}: {val!r} (len={len(val)})")
    for label, mapping in (
        ("EXPECTED_V3_SHAS", EXPECTED_V3_SHAS),
        ("PINNED_NIST_SHAS", PINNED_NIST_SHAS),
        ("PINNED_RFC_SHAS", PINNED_RFC_SHAS),
    ):
        if not mapping:
            raise ValueError(f"Empty pin map: {label}")
        for k, val in mapping.items():
            if not HEX64_RE.fullmatch(val):
                raise ValueError(f"Malformed SHA-256 pin {label}[{k!r}]: {val!r} (len={len(val)})")
    for label, shards in (
        ("PINNED_GUTENBERG_SHARDS", PINNED_GUTENBERG_SHARDS),
        ("PINNED_ARXIV_SHARDS_VERIFIED", PINNED_ARXIV_SHARDS_VERIFIED),
    ):
        for fname, sha, sz in shards:
            if not HEX64_RE.fullmatch(sha) or sz <= 0:
                raise ValueError(f"Malformed shard pin {label}[{fname!r}]: sha={sha!r} size={sz}")
    for rev_name, rev_val in (
        ("WEBINSTRUCT_REV", WEBINSTRUCT_REV),
        ("PINNED_GUTENBERG_REV", PINNED_GUTENBERG_REV),
        ("PINNED_ARXIV_REV", PINNED_ARXIV_REV),
    ):
        if not HEX40_RE.fullmatch(rev_val):
            raise ValueError(f"Malformed 40-hex revision pin {rev_name}: {rev_val!r}")
    for rname, cfg in WAVE2_REPOS.items():
        rsha = str(cfg.get("pinned_sha") or "")
        if not HEX40_RE.fullmatch(rsha):
            raise ValueError(f"Malformed 40-hex Git pin WAVE2_REPOS[{rname!r}]: {rsha!r}")


def _load_verified_v3_bundle(
    held_dir: Path,
    model_dir: Path,
) -> tuple[Any, Tokenizer, Any, int, dict[str, str], dict[str, Any]]:
    """Single-read `O_NOFOLLOW` `dir_fd` verification of pinned v3 `SHA256SUMS` + payloads + tokenizer."""
    held_fd = _open_dir_nofollow(held_dir)
    try:
        sums_bytes = _read_regular_file_bytes_dirfd(held_fd, "SHA256SUMS", str(held_dir))
        sums_sha = hashlib.sha256(sums_bytes).hexdigest()
        if sums_sha != EXPECTED_V3_SHA256SUMS_SHA:
            raise RuntimeError(
                f"v3 SHA256SUMS file digest mismatch: expected {EXPECTED_V3_SHA256SUMS_SHA}, got {sums_sha}"
            )
        sums_entries: dict[str, str] = {}
        for lineno, ln in enumerate(sums_bytes.decode("utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            parts = ln.strip().split()
            if len(parts) != 2 or not HEX64_RE.fullmatch(parts[0]):
                raise RuntimeError(f"Malformed line {lineno} in v3 SHA256SUMS: {ln!r}")
            if parts[1] in sums_entries:
                raise RuntimeError(f"Duplicate filename {parts[1]!r} in v3 SHA256SUMS")
            sums_entries[parts[1]] = parts[0]

        verified_v3: dict[str, str] = {"SHA256SUMS": sums_sha}
        blobs: dict[str, bytes] = {}
        for fn, pinned_sha in EXPECTED_V3_SHAS.items():
            if sums_entries.get(fn) != pinned_sha:
                raise RuntimeError(
                    f"v3 SHA256SUMS mismatch for {fn}: expected {pinned_sha}, got {sums_entries.get(fn)!r}"
                )
            raw = _read_regular_file_bytes_dirfd(held_fd, fn, str(held_dir))
            actual = hashlib.sha256(raw).hexdigest()
            if actual != pinned_sha:
                raise RuntimeError(f"v3 digest mismatch for {fn}: expected {pinned_sha}, got {actual}")
            verified_v3[fn] = actual
            blobs[fn] = raw
    finally:
        os.close(held_fd)

    rdata = json.loads(blobs["DATASET_PROVENANCE_RECEIPT.json"].decode("utf-8"), parse_constant=_reject_json_constant)
    tok_meta = rdata.get("tokenizer") or {}
    vocab_size = int(tok_meta.get("vocab_size") or 0)
    if vocab_size <= 0:
        raise RuntimeError("Invalid vocab_size in v3 provenance receipt")

    model_fd = _open_dir_nofollow(model_dir)
    try:
        tok_blobs: dict[str, bytes] = {}
        for fname in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
            exp = tok_meta.get(f"{fname}_sha256")
            if not exp or not HEX64_RE.fullmatch(str(exp)):
                raise RuntimeError(f"v3 provenance receipt missing valid {fname}_sha256")
            raw = _read_regular_file_bytes_dirfd(model_fd, fname, str(model_dir))
            actual = hashlib.sha256(raw).hexdigest()
            if actual != exp:
                raise RuntimeError(f"Tokenizer artifact hash mismatch for {fname}: expected {exp}, got {actual}")
            tok_blobs[fname] = raw
    finally:
        os.close(model_fd)

    fast_tok = Tokenizer.from_str(tok_blobs["tokenizer.json"].decode("utf-8"))
    if fast_tok.get_vocab_size() != vocab_size:
        raise RuntimeError(f"Tokenizer vocab_size {fast_tok.get_vocab_size()} != receipt {vocab_size}")

    jinja_tmpl = _compile_jinja_template(tok_blobs["chat_template.jinja"].decode("utf-8"))

    decontam = _build_decontam_from_verified_bytes([
        blobs["public_held1_raw.ids"],
        blobs["public_held1_replies.ids"],
        blobs["public_probe.ids"],
    ])
    if len(decontam.docs) != 84:
        raise RuntimeError(f"Expected 84 held/probe docs in pinned v3, got {len(decontam.docs)}")
    return decontam, fast_tok, jinja_tmpl, vocab_size, verified_v3, rdata


def _ensure_verified_hf_shard(
    *,
    shard_cache_dir: Path,
    repo_id: str,
    rev: str,
    filename: str,
    expected_sha256: str,
    expected_size: int,
    timeout_s: int = 180,
) -> Path:
    """Download (if uncached) & verify a pinned HF LFS shard by exact byte-count + SHA-256 before use.
    Uses `O_NOFOLLOW` `dir_fd` operations and atomic replacement inside `shard_cache_dir`."""
    if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
        raise ValueError(f"Invalid shard filename: {filename!r}")
    _assert_no_symlinks(shard_cache_dir.parent)
    if not shard_cache_dir.exists():
        shard_cache_dir.mkdir(mode=0o700, exist_ok=False)
    cache_fd = _open_dir_nofollow(shard_cache_dir)
    try:
        # Check existing verified shard in cache via dir_fd
        try:
            fd = os.open(filename, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=cache_fd)
        except FileNotFoundError:
            fd = -1
        if fd >= 0:
            h = hashlib.sha256()
            nbytes = 0
            with os.fdopen(fd, "rb") as fh:
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    nbytes += len(chunk)
                    h.update(chunk)
            if nbytes == expected_size and h.hexdigest() == expected_sha256:
                return shard_cache_dir / filename
            raise RuntimeError(
                f"Cached shard corrupted at {shard_cache_dir / filename}: "
                f"size={nbytes} (exp {expected_size}) sha256={h.hexdigest()} (exp {expected_sha256})"
            )

        url = f"https://huggingface.co/datasets/{repo_id}/resolve/{rev}/{filename}"
        if not _is_approved_hf_https_url(url):
            raise ValueError(f"Unapproved shard URL: {url!r}")
        opener = urllib.request.build_opener(_ApprovedHFRedirectHandler())
        req = urllib.request.Request(url, headers={"User-Agent": "synkling-public-queue-builder/2.0"})
        tmp_name = f".{filename}.tmp.{os.getpid()}.{time.time_ns()}.{os.urandom(6).hex()}"
        tmp_fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=cache_fd,
        )
        ok = False
        try:
            h = hashlib.sha256()
            total = 0
            with os.fdopen(tmp_fd, "wb") as out_fh:
                with opener.open(req, timeout=timeout_s) as resp:
                    final_url = resp.geturl()
                    if not _is_approved_hf_https_url(final_url):
                        raise ValueError(f"Unapproved final redirect URL: {final_url!r}")
                    while True:
                        buf = resp.read(1 << 20)
                        if not buf:
                            break
                        total += len(buf)
                        if total > min(MAX_SHARD_DOWNLOAD_BYTES, expected_size + 1):
                            raise RuntimeError(f"Shard {filename} exceeded expected size {expected_size}")
                        h.update(buf)
                        out_fh.write(buf)
                out_fh.flush()
                os.fsync(out_fh.fileno())
            actual_sha = h.hexdigest()
            if total != expected_size or actual_sha != expected_sha256:
                raise RuntimeError(
                    f"Downloaded shard mismatch for {filename}: "
                    f"size={total} (exp {expected_size}) sha256={actual_sha} (exp {expected_sha256})"
                )
            os.replace(tmp_name, filename, src_dir_fd=cache_fd, dst_dir_fd=cache_fd)
            os.fsync(cache_fd)
            ok = True
        finally:
            if not ok:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp_name, dir_fd=cache_fd)
        return shard_cache_dir / filename
    finally:
        os.close(cache_fd)


def _open_verified_gzip_shard(shard_path: Path, expected_sha256: str, expected_size: int) -> io.BufferedReader:
    """Open a cached shard via `O_NOFOLLOW` `dir_fd`, re-verifying SHA-256 on the exact open FD before gzip decode."""
    dir_fd = _open_dir_nofollow(shard_path.parent)
    try:
        fd = os.open(shard_path.name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    raw_fh = os.fdopen(fd, "rb")
    try:
        h = hashlib.sha256()
        total = 0
        while True:
            buf = raw_fh.read(1 << 20)
            if not buf:
                break
            total += len(buf)
            h.update(buf)
        if total != expected_size or h.hexdigest() != expected_sha256:
            raise RuntimeError(f"Shard FD re-verification failed for {shard_path}")
        raw_fh.seek(0)
        return raw_fh
    except Exception:
        raw_fh.close()
        raise


def _git_read_blobs_sha1_verified(
    repo_name: str,
    repo_dir: Path,
    wanted_shas_and_paths: list[tuple[str, str]],
    *,
    min_bytes: int,
    max_bytes: int,
) -> list[tuple[str, bytes]]:
    """Read Git blobs from `repo_dir` and independently recompute `sha1(b'blob <n>\\0' + data) == exp_sha`."""
    base_cmd = ["git", "--no-replace-objects", "-c", "remote.origin.promisor=false", "-C", str(repo_dir)]
    sized: list[tuple[str, str]] = []
    for start in range(0, len(wanted_shas_and_paths), 256):
        chunk = wanted_shas_and_paths[start : start + 256]
        stdin_b = "".join(f"{sha}\n" for sha, _ in chunk).encode("ascii")
        res = subprocess.run(
            base_cmd + ["cat-file", "--batch-check"],
            input=stdin_b,
            capture_output=True,
            check=False,
            timeout=60,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git cat-file --batch-check failed for {repo_name}")
        lines = res.stdout.decode("utf-8", errors="replace").splitlines()
        if len(lines) != len(chunk):
            raise RuntimeError(f"git cat-file --batch-check truncated for {repo_name}")
        for (exp_sha, label), hline in zip(chunk, lines, strict=True):
            hp = hline.split()
            if len(hp) != 3 or hp[0] != exp_sha or hp[1] != "blob" or not hp[2].isdigit():
                raise RuntimeError(f"Fail-closed git --batch-check error in {repo_name} ({label}): {hline!r}")
            sz = int(hp[2])
            if min_bytes <= sz <= max_bytes:
                sized.append((exp_sha, label))

    out: list[tuple[str, bytes]] = []
    for start in range(0, len(sized), 64):
        chunk = sized[start : start + 64]
        stdin_b = "".join(f"{sha}\n" for sha, _ in chunk).encode("ascii")
        res = subprocess.run(
            base_cmd + ["cat-file", "--batch"],
            input=stdin_b,
            capture_output=True,
            check=False,
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git cat-file --batch failed for {repo_name}")
        raw_out = res.stdout
        pos = 0
        for exp_sha, label in chunk:
            nl = raw_out.find(b"\n", pos)
            if nl < 0:
                raise RuntimeError(f"Incomplete git cat-file --batch stream for {repo_name}")
            header = raw_out[pos:nl].decode("utf-8", errors="replace").strip()
            pos = nl + 1
            hp = header.split()
            if len(hp) != 3 or hp[0] != exp_sha or hp[1] != "blob" or not hp[2].isdigit():
                raise RuntimeError(f"Mismatched git blob header in {repo_name} ({label}): {header!r}")
            nbytes = int(hp[2])
            if pos + nbytes >= len(raw_out) or raw_out[pos + nbytes : pos + nbytes + 1] != b"\n":
                raise RuntimeError(f"Truncated git blob payload in {repo_name} ({label})")
            blob = raw_out[pos : pos + nbytes]
            pos += nbytes + 1
            # Independently recompute Git blob object SHA-1 over the returned bytes!
            calc_sha = hashlib.sha1(f"blob {len(blob)}\0".encode("ascii") + blob).hexdigest()
            if calc_sha != exp_sha:
                raise RuntimeError(
                    f"Git blob SHA-1 verification failed for {repo_name} ({label}): "
                    f"expected {exp_sha}, computed {calc_sha}"
                )
            out.append((label, blob))
        if pos != len(raw_out):
            raise RuntimeError(f"Trailing bytes in git cat-file --batch for {repo_name}")
    return out


def _read_repo_blobs_verified(
    repo_name: str,
    repo_dir: Path,
    pinned_sha: str,
    rng: random.Random,
    *,
    sparse_prefixes: list[str] | None,
    exts: tuple[str, ...],
    max_blobs: int = 260,
) -> list[tuple[str, str]]:
    base_cmd = ["git", "--no-replace-objects", "-c", "remote.origin.promisor=false", "-C", str(repo_dir)]
    ls = subprocess.check_output(base_cmd + ["ls-tree", "-r", pinned_sha], text=True, errors="ignore", timeout=60)
    candidates: list[tuple[str, str]] = []
    for ln in ls.splitlines():
        if "\t" not in ln:
            continue
        meta, rel = ln.split("\t", 1)
        parts = meta.split()
        if len(parts) < 3 or parts[1] != "blob" or parts[0] not in ("100644", "100755"):
            continue
        if sparse_prefixes and not any(rel == p or rel.startswith(p + "/") for p in sparse_prefixes):
            continue
        low = rel.lower()
        if not rel.endswith(exts) or "/test" in low or "/tests/" in low or "third_party/" in low or "vendor/" in low:
            continue
        candidates.append((parts[2], f"{repo_name}/{rel}"))
    if not candidates:
        return []
    rng.shuffle(candidates)
    if len(candidates) > max_blobs:
        candidates = candidates[:max_blobs]
    raw_blobs = _git_read_blobs_sha1_verified(repo_name, repo_dir, candidates, min_bytes=500, max_bytes=250_000)
    out: list[tuple[str, str]] = []
    for canonical, raw_bytes in raw_blobs:
        if b"\x00" in raw_bytes:
            continue
        txt = raw_bytes.decode("utf-8", errors="ignore")
        if EVAL_CONTAMINATION_RE.search(txt):
            continue
        cleaned = strip_leading_license_header(txt).strip()
        if len(cleaned) >= 400:
            out.append((canonical, cleaned))
    return out


def _extract_standard_ebook_sha1_verified(repo_name: str, repo_dir: Path, pinned_sha: str) -> list[tuple[str, str]]:
    base_cmd = ["git", "--no-replace-objects", "-c", "remote.origin.promisor=false", "-C", str(repo_dir)]
    ls = subprocess.check_output(base_cmd + ["ls-tree", "-r", pinned_sha], text=True, errors="ignore", timeout=60)
    skip_stems = {"colophon", "imprint", "titlepage", "uncopyright", "loi", "halftitlepage", "endnotes"}
    wanted: list[tuple[str, str]] = []
    for ln in ls.splitlines():
        if "\t" not in ln:
            continue
        meta, rel = ln.split("\t", 1)
        parts = meta.split()
        if len(parts) < 3 or parts[1] != "blob" or parts[0] not in ("100644", "100755"):
            continue
        if not rel.startswith("src/epub/text/") or not rel.endswith(".xhtml"):
            continue
        if Path(rel).stem.lower() in skip_stems:
            continue
        wanted.append((parts[2], rel))
    wanted.sort(key=lambda x: x[1])
    if not wanted:
        return []
    raw_blobs = _git_read_blobs_sha1_verified(repo_name, repo_dir, wanted, min_bytes=500, max_bytes=5_000_000)
    chapters: list[tuple[str, str]] = []
    for rel, raw_bytes in raw_blobs:
        root = ET.fromstring(raw_bytes.decode("utf-8", errors="ignore"))
        body = next((el for el in root.iter() if el.tag.endswith("body")), None)
        if body is None:
            continue
        paras = []
        for el in body.iter():
            tag = el.tag.rsplit("}", 1)[-1].lower()
            if tag in ("p", "h1", "h2", "h3", "h4", "blockquote", "li"):
                txt = re.sub(r"\s+", " ", html.unescape("".join(el.itertext()).strip()))
                if txt:
                    paras.append(txt)
        joined = "\n\n".join(paras).strip()
        if len(joined) >= 1000:
            chapters.append((Path(rel).stem, joined))
    return chapters


def _slice_paragraph_excerpts(
    text: str,
    rng: random.Random,
    *,
    min_chars: int,
    max_chars: int,
    max_slices: int,
) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) >= 40]
    if not paras:
        return []
    blocks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    target = rng.randint(min_chars, max_chars)
    for para in paras:
        if len(para) > max_chars:
            if cur and cur_len >= min_chars:
                blocks.append("\n\n".join(cur))
            cur, cur_len = [], 0
            continue
        if cur and cur_len + len(para) + 2 > target:
            if cur_len >= min_chars:
                blocks.append("\n\n".join(cur))
            cur = [para]
            cur_len = len(para)
            target = rng.randint(min_chars, max_chars)
        else:
            cur.append(para)
            cur_len += len(para) + (2 if cur_len else 0)
    if cur and cur_len >= min_chars:
        blocks.append("\n\n".join(cur))
    if not blocks:
        return []
    if len(blocks) > max_slices:
        step = len(blocks) / float(max_slices)
        chosen = []
        for i in range(max_slices):
            lo = int(i * step)
            hi = max(lo + 1, int((i + 1) * step))
            chosen.append(blocks[rng.randrange(lo, min(hi, len(blocks)))])
        return chosen
    return blocks


def _slice_code_excerpts(
    code: str,
    rng: random.Random,
    *,
    min_chars: int,
    max_chars: int,
    max_slices: int,
) -> list[str]:
    if len(code) < min_chars:
        return []
    if len(code) <= max_chars:
        return [code.strip()]
    lines = code.splitlines()
    blocks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    target = rng.randint(min_chars, max_chars)
    for ln in lines:
        if cur and cur_len + len(ln) + 1 > target:
            if cur_len >= min_chars:
                blocks.append("\n".join(cur).strip())
            cur = [ln]
            cur_len = len(ln)
            target = rng.randint(min_chars, max_chars)
        else:
            cur.append(ln)
            cur_len += len(ln) + (1 if cur_len else 0)
    if cur and cur_len >= min_chars:
        blocks.append("\n".join(cur).strip())
    if len(blocks) > max_slices:
        return rng.sample(blocks, max_slices)
    return blocks


def _is_clean_text_prompt(
    prompt: str,
    *,
    check_math_box_leak: bool = False,
    check_missing_modality: bool = False,
    check_fill_or_mcq: bool = False,
) -> bool:
    if CJK_RE.search(prompt):
        return False
    if JUNK_PROMPT_RE.search(prompt):
        return False
    if EVAL_CONTAMINATION_RE.search(prompt) or PROMPT_HAZARD_RE.search(prompt):
        return False
    if check_missing_modality and MISSING_MODALITY_RE.search(prompt):
        return False
    if check_fill_or_mcq and (FILL_BLANK_RE.search(prompt) or MCQ_OR_BOOL_RE.search(prompt)):
        return False
    return not (check_math_box_leak and LEAKED_BOXED_RE.search(prompt))


def _row_has_secret(serialized_json: str) -> bool:
    return bool(_contains_secret(serialized_json, "") or EXTRA_SECRET_RE.search(serialized_json))


def _extract_source_members_from_text(
    text: str,
    used_books: set[str],
    used_arxiv_ids: set[str],
) -> int:
    """Extract individual `gutenberg:<id>`, `standardebooks:<name>`, and bare `arxiv:<id>` references."""
    found = 0
    for gid in GUTENBERG_ID_RE.findall(text):
        used_books.add(f"gutenberg:{gid}")
        found += 1
    for sname in SE_NAME_RE.findall(text):
        used_books.add(f"standardebooks:{sname.lower()}")
        found += 1
    for aid in ARXIV_ID_RE.findall(text):
        used_arxiv_ids.add(aid)
        found += 1
    return found


def _extract_user_turns_from_prompt_ids(p_ids: list[int], fast_tok: Tokenizer) -> list[str]:
    """Extract every individual `<|message_user|><|content_text|>...<|end_message|>` turn span."""
    turns: list[str] = []
    n = len(p_ids)
    i = 0
    while i + 1 < n:
        if p_ids[i] == MESSAGE_USER_TOKEN_ID and p_ids[i + 1] == CONTENT_TEXT_TOKEN_ID:
            j = i + 2
            while j < n and p_ids[j] != END_MESSAGE_TOKEN_ID:
                j += 1
            if j >= n:
                raise RuntimeError("Unterminated <|message_user|> block in prompt_token_ids")
            turn_txt = fast_tok.decode(p_ids[i + 2 : j], skip_special_tokens=False)
            if not turn_txt.strip():
                raise RuntimeError("Empty decoded <|message_user|> turn in prompt_token_ids")
            turns.append(turn_txt)
            i = j + 1
        else:
            i += 1
    if not turns:
        raise RuntimeError("No <|message_user|><|content_text|> span found in prompt_token_ids")
    return turns


def _extract_source_members_from_headers(
    text: str,
    used_books: set[str],
    used_arxiv_ids: set[str],
    *,
    ctx: str = "",
) -> int:
    """Extract members strictly from CRLF-normalized single-line headers; fail closed if ANY matched header lacks an ID."""
    norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
    found = 0
    for m in BUNDLE_HEADER_CANDIDATE_RE.finditer(norm_text):
        line_found = _extract_source_members_from_text(m.group(0), used_books, used_arxiv_ids)
        if line_found == 0:
            raise RuntimeError(
                f"Malformed/unidentifiable bundle header at {ctx or '<text>'}: {m.group(0)!r}"
            )
        found += line_found
    return found


def _load_exclusions_single_pass(
    paths: list[Path],
    *,
    fast_tok: Tokenizer,
    vocab_size: int,
) -> tuple[set[str], set[str], set[str], set[str], dict[str, str]]:
    """Fail-closed single-read extraction of ALL prior IDs (`id` & `orig_id`), prompt SHA-256s
    (exact + normalized for every individual decoded user turn and stored prompt),
    plus every individual book (`gutenberg:*` + `standardebooks:*`) and arXiv ID."""
    used_ids: set[str] = set()
    used_shas: set[str] = set()
    used_books: set[str] = set()
    used_arxiv_ids: set[str] = set()
    file_shas: dict[str, str] = {}

    for p in paths:
        raw = _read_regular_file_bytes(p)
        file_shas[str(p)] = hashlib.sha256(raw).hexdigest()
        for lineno, ln in enumerate(raw.decode("utf-8").split("\n"), start=1):
            if not ln.strip():
                continue
            ctx = f"{p}:{lineno}"
            obj = json.loads(ln, parse_constant=_reject_json_constant)
            if not isinstance(obj, dict):
                raise RuntimeError(f"Non-object JSON line at {ctx}")

            for id_field in ("id", "orig_id"):
                val = obj.get(id_field)
                if isinstance(val, str) and val.strip():
                    used_ids.add(val.strip())

            members_found = 0
            skeys = obj.get("source_keys")
            if isinstance(skeys, list):
                for sk in skeys:
                    if isinstance(sk, str):
                        members_found += _extract_source_members_from_text(sk, used_books, used_arxiv_ids)
            src = str(obj.get("source") or "").strip()
            if src:
                for part in src.split("+"):
                    clean_part = part.split("#", 1)[0].strip()
                    members_found += _extract_source_members_from_text(clean_part, used_books, used_arxiv_ids)

            got_identity = False
            pr: str | None = None
            pr_norm_sha: str | None = None
            pr_exact_sha: str | None = None
            if "prompt" in obj and obj["prompt"] is not None:
                raw_pr = obj["prompt"]
                if not isinstance(raw_pr, str) or not raw_pr.strip():
                    raise RuntimeError(f"Empty or non-string prompt field at {ctx}: {raw_pr!r}")
                pr = raw_pr
                pr_norm_sha = _norm_prompt_sha(pr)
                pr_exact_sha = hashlib.sha256(pr.encode("utf-8")).hexdigest()
                used_shas.add(pr_norm_sha)
                used_shas.add(pr_exact_sha)
                members_found += _extract_source_members_from_headers(pr, used_books, used_arxiv_ids, ctx=ctx)
                got_identity = True

            psha_raw = obj.get("prompt_sha256")
            if psha_raw is not None:
                if not isinstance(psha_raw, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", psha_raw.strip()):
                    raise RuntimeError(f"Malformed prompt_sha256 at {ctx}: {psha_raw!r}")
                psha_norm = psha_raw.strip().lower()
                # Accept either whitespace-normalized SHA-256 (new queues) OR exact UTF-8 SHA-256 (legacy Wave 2)
                if pr_norm_sha is not None and psha_norm not in (pr_norm_sha, pr_exact_sha):
                    raise RuntimeError(
                        f"Inconsistent prompt_sha256 vs prompt at {ctx}: "
                        f"{psha_norm} not in ({pr_norm_sha}, {pr_exact_sha})"
                    )
                used_shas.add(psha_norm)
                got_identity = True

            rsha_raw = obj.get("raw_prompt_sha256")
            if rsha_raw is not None:
                if not isinstance(rsha_raw, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", rsha_raw.strip()):
                    raise RuntimeError(f"Malformed raw_prompt_sha256 at {ctx}: {rsha_raw!r}")
                used_shas.add(rsha_raw.strip().lower())
                got_identity = True

            if "prompt_token_ids" in obj and obj["prompt_token_ids"] is not None:
                p_ids = obj["prompt_token_ids"]
                if not _validate_id_list(p_ids, vocab_size):
                    raise RuntimeError(f"Invalid prompt_token_ids at {ctx}")
                user_turns = _extract_user_turns_from_prompt_ids(p_ids, fast_tok)
                joined_txt = "\n\n".join(user_turns)
                if pr_exact_sha is not None and joined_txt != pr:
                    raise RuntimeError(
                        f"Decoded prompt_token_ids disagrees exactly with prompt field at {ctx}"
                    )
                for turn in user_turns:
                    used_shas.add(_norm_prompt_sha(turn))
                    used_shas.add(hashlib.sha256(turn.encode("utf-8")).hexdigest())
                    members_found += _extract_source_members_from_headers(turn, used_books, used_arxiv_ids, ctx=ctx)
                if len(user_turns) > 1:
                    used_shas.add(_norm_prompt_sha(joined_txt))
                    used_shas.add(hashlib.sha256(joined_txt.encode("utf-8")).hexdigest())
                got_identity = True

            if not got_identity:
                raise RuntimeError(f"Exclusion row lacks verifiable prompt identity at {ctx}")
            if LEGACY_BUNDLE_HINT_RE.search(src) and members_found == 0:
                raise RuntimeError(f"Multi-doc bundle row at {ctx} (source={src!r}) yielded zero member source IDs")

    return used_ids, used_shas, used_books, used_arxiv_ids, file_shas


def _load_verified_nist_docs(nist_dir: Path) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Single-read `O_NOFOLLOW` `dir_fd` verification of all 8 pinned NIST SP 800-series markdown docs."""
    nist_fd = _open_dir_nofollow(nist_dir)
    docs: list[tuple[str, str]] = []
    shas: dict[str, str] = {}
    try:
        for fname, pinned_sha in sorted(PINNED_NIST_SHAS.items()):
            raw = _read_regular_file_bytes_dirfd(nist_fd, fname, str(nist_dir))
            actual = hashlib.sha256(raw).hexdigest()
            if actual != pinned_sha:
                raise RuntimeError(f"NIST digest mismatch for {fname}: expected {pinned_sha}, got {actual}")
            txt = raw.decode("utf-8", errors="strict").strip()
            if len(txt) < 2000 or EVAL_CONTAMINATION_RE.search(txt):
                raise RuntimeError(f"Invalid or contaminated NIST document: {fname}")
            docs.append((Path(fname).stem, txt))
            shas[fname] = actual
    finally:
        os.close(nist_fd)
    return docs, shas


def _load_verified_rfcs(rfcs_dir: Path) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Single-read `O_NOFOLLOW` `dir_fd` verification of ALL 102 pinned landmark IETF RFCs (fail-closed)."""
    rfcs_fd = _open_dir_nofollow(rfcs_dir)
    out: list[tuple[str, str]] = []
    hashes: dict[str, str] = {}
    try:
        for fname, pinned_sha in sorted(PINNED_RFC_SHAS.items()):
            raw = _read_regular_file_bytes_dirfd(rfcs_fd, fname, str(rfcs_dir))
            actual = hashlib.sha256(raw).hexdigest()
            if actual != pinned_sha:
                raise RuntimeError(f"RFC digest mismatch for {fname}: expected {pinned_sha}, got {actual}")
            txt = raw.decode("utf-8", errors="ignore").strip()
            if len(txt) < 2000 or EVAL_CONTAMINATION_RE.search(txt):
                raise RuntimeError(f"Invalid or contaminated RFC document: {fname}")
            hashes[fname] = actual
            out.append((f"ietf_rfc:{Path(fname).stem}", txt))
    finally:
        os.close(rfcs_fd)
    return out, hashes


def _load_verified_curated_gutenberg_ids(gutenberg_ids_path: Path) -> set[int]:
    """Single-read `O_NOFOLLOW` SHA-256 verification of `curated_gutenberg_ids.json` before JSON parsing."""
    raw = _read_regular_file_bytes(gutenberg_ids_path)
    actual = hashlib.sha256(raw).hexdigest()
    if actual != PINNED_CURATED_GUTENBERG_SHA256:
        raise RuntimeError(
            f"curated_gutenberg_ids.json digest mismatch: expected {PINNED_CURATED_GUTENBERG_SHA256}, got {actual}"
        )
    data = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
    raw_ids = data.get("gutenberg_ids") if isinstance(data, dict) else None
    if not isinstance(raw_ids, list) or not raw_ids:
        raise RuntimeError("Invalid curated_gutenberg_ids.json structure")
    return {int(x) for x in raw_ids}


def _load_unused_standard_ebooks_verified(
    se_dir: Path,
    v3_receipt_data: dict[str, Any],
    used_books: set[str],
) -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    """Load strictly UNUSED pinned Standard Ebooks with Git blob SHA-1 recomputation."""
    _assert_no_symlinks(se_dir)
    pinned: dict[str, tuple[str, str]] = {}
    prov = v3_receipt_data.get("provenance") or {}
    for row in prov.get("pillar4_curated_gutenberg_and_se") or []:
        sid = str(row.get("source_id") or "")
        up = str(row.get("upstream") or "")
        cm = str(row.get("commit") or "")
        if sid and up and cm:
            pinned[sid] = (up, cm)

    books: list[tuple[str, str, str]] = []
    verified_shas: dict[str, str] = {}
    for se_name, expected_url in STANDARD_EBOOKS_REPOS:
        book_key = f"standardebooks:{se_name}"
        if book_key in used_books:
            continue
        if se_name not in pinned or pinned[se_name][0].rstrip("/") != expected_url.rstrip("/"):
            raise RuntimeError(f"Standard Ebook {se_name} missing/mismatched pin in v3 receipt")
        pin_sha = pinned[se_name][1]
        repo_dir = se_dir / se_name
        sha = _verify_git_repo_strict(se_name, repo_dir, expected_url=expected_url, pinned_sha=pin_sha)
        verified_shas[se_name] = sha
        chapters = _extract_standard_ebook_sha1_verified(se_name, repo_dir, sha)
        full_txt = "\n\n".join(ch_txt for _, ch_txt in chapters).strip()
        if len(full_txt) >= 8000 and not EVAL_CONTAMINATION_RE.search(full_txt):
            books.append((book_key, full_txt, "CC0-1.0"))
    return books, verified_shas


def _load_unused_gutenberg_from_pinned_shards(
    *,
    shard_cache_dir: Path,
    allowed_gids: set[int],
    used_books: set[str],
    max_books: int,
) -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    """Download/verify exact pinned LFS shards of `common-pile/project_gutenberg_filtered` and extract unused books."""
    used_gids = {
        int(b.split(":", 1)[1])
        for b in used_books
        if b.startswith("gutenberg:") and b.split(":", 1)[1].isdigit()
    }
    target_gids = allowed_gids - set(STANDARD_EBOOKS_GUTENBERG_IDS) - used_gids
    books: list[tuple[str, str, str]] = []
    seen: set[int] = set()
    verified_shards: dict[str, str] = {}

    for fname, sha256_hex, expected_size in PINNED_GUTENBERG_SHARDS:
        if len(books) >= max_books:
            break
        shard_path = _ensure_verified_hf_shard(
            shard_cache_dir=shard_cache_dir,
            repo_id=PINNED_GUTENBERG_DATASET,
            rev=PINNED_GUTENBERG_REV,
            filename=fname,
            expected_sha256=sha256_hex,
            expected_size=expected_size,
        )
        verified_shards[fname] = sha256_hex
        with (
            _open_verified_gzip_shard(shard_path, sha256_hex, expected_size) as raw_fh,
            gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz,
        ):
                for raw_ln in gz:
                    if not raw_ln.strip():
                        continue
                    row = json.loads(raw_ln.decode("utf-8"), parse_constant=_reject_json_constant)
                    gid_raw = row.get("id") or (row.get("metadata") or {}).get("id")
                    try:
                        gid = int(str(gid_raw).strip())
                    except Exception:
                        continue
                    if gid not in target_gids or gid in seen:
                        continue
                    txt = clean_gutenberg_text(str(row.get("text") or ""))
                    if len(txt) < 8000 or len(txt) > 1_800_000 or EVAL_CONTAMINATION_RE.search(txt):
                        continue
                    seen.add(gid)
                    books.append((f"gutenberg:{gid}", txt, "Public-Domain-Gutenberg"))
                    if len(books) >= max_books:
                        break
    return books, verified_shards


def _load_unused_arxiv_from_pinned_shards(
    *,
    shard_cache_dir: Path,
    used_arxiv_ids: set[str],
    max_papers: int,
) -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    """Download/verify exact pinned LFS shards of `common-pile/arxiv_papers_filtered` (strict CC-BY/CC0/PDM only)."""
    papers: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    verified_shards: dict[str, str] = {}

    for fname, sha256_hex, expected_size in PINNED_ARXIV_SHARDS_VERIFIED:
        if len(papers) >= max_papers:
            break
        shard_path = _ensure_verified_hf_shard(
            shard_cache_dir=shard_cache_dir,
            repo_id=PINNED_ARXIV_DATASET,
            rev=PINNED_ARXIV_REV,
            filename=fname,
            expected_sha256=sha256_hex,
            expected_size=expected_size,
        )
        verified_shards[fname] = sha256_hex
        with (
            _open_verified_gzip_shard(shard_path, sha256_hex, expected_size) as raw_fh,
            gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz,
        ):
                for raw_ln in gz:
                    if not raw_ln.strip():
                        continue
                    row = json.loads(raw_ln.decode("utf-8"), parse_constant=_reject_json_constant)
                    aid = re.sub(r"v\d+$", "", str(row.get("id") or "").strip(), flags=re.I)
                    if not aid or aid in used_arxiv_ids or aid in seen:
                        continue
                    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                    lic = str(meta.get("license") or "").strip()
                    if lic not in STRICT_ARXIV_OPEN_LICENSES:
                        continue
                    txt = str(row.get("text") or "").strip()
                    if len(txt) < 12_000 or len(txt) > 600_000:
                        continue
                    title = _extract_arxiv_title_strict(meta, txt)
                    if len(title) < 8:
                        continue
                    if EVAL_CONTAMINATION_RE.search(title) or EVAL_CONTAMINATION_RE.search(txt):
                        continue
                    if not HARD_STEM_TITLE_RE.search(title) or NON_STEM_BLOCK_RE.search(title):
                        continue
                    seen.add(aid)
                    papers.append((f"arxiv:{aid}", txt, lic))
                    if len(papers) >= max_papers:
                        break
    return papers, verified_shards


# Full docutils/reST section-underline adornment class (all 32 ASCII punctuation chars)
RST_ADORNMENT_RE = r"[!\"#$%&'()*+,\-./:;<=>?@\[\]\\^_`{|}~]{3,}"
PEP_COPYRIGHT_HDR_RE = re.compile(rf"(?m)^Copyright[ \t]*\n({RST_ADORNMENT_RE})[ \t]*\n")
PEP_NEXT_SECTION_RE = re.compile(rf"(?m)^[^\s].*\n{RST_ADORNMENT_RE}[ \t]*(?:\n|$)")
PEP_RST_URL_TARGET_RE = re.compile(r"^\.\.[ \t]+_[^:\n]+:[ \t]+https?://\S+[ \t]*$")
PEP_RST_URL_CONT_RE = re.compile(r"^[ \t]+https?://\S+[ \t]*$")
PEP_EXACT_PD_SENTENCES: frozenset[str] = frozenset({
    "this document has been placed in the public domain.",
    "this document has been placed into the public domain.",
    "this document is placed in the public domain.",
    "this document is in the public domain.",
    "this document is placed in the public domain or under the cc0-1.0-universal license, whichever is more permissive.",
    "this document is placed in the public domain or under the `cc0-1.0-universal license <cc0_>`__, whichever is more permissive.",
    "this document has been placed in the public domain under the terms of the cc0 1.0 license: https://creativecommons.org/publicdomain/zero/1.0/",
})


def _is_public_domain_pep(pep_text: str) -> bool:
    """Admit ONLY PEPs whose isolated Copyright section matches an exact canonical PSF Public Domain / CC0 sentence,
    with ONLY trailing reST HTTP(S) hyperlink target definitions allowed afterward."""
    norm = pep_text.replace("\r\n", "\n").replace("\r", "\n")
    matches = list(PEP_COPYRIGHT_HDR_RE.finditer(norm))
    if not matches:
        return False
    body = norm[matches[-1].end() :]
    nxt = PEP_NEXT_SECTION_RE.search(body)
    if nxt is not None:
        body = body[: nxt.start()]
    prose_lines: list[str] = []
    in_trailing_links = False
    for ln in body.split("\n"):
        if not in_trailing_links:
            if PEP_RST_URL_TARGET_RE.match(ln):
                in_trailing_links = True
                continue
            prose_lines.append(ln)
        else:
            if not ln.strip() or PEP_RST_URL_TARGET_RE.match(ln) or PEP_RST_URL_CONT_RE.match(ln):
                continue
            return False
    sec = re.sub(r"\s+", " ", " ".join(prose_lines)).strip().lower()
    return sec in PEP_EXACT_PD_SENTENCES


def _build_candidates(
    *,
    overnight_queue: Path,
    cache_dir: Path,
    curated_gutenberg_json: Path,
    v3_receipt_data: dict[str, Any],
    used_books: set[str],
    used_arxiv_ids: set[str],
    rng: random.Random,
    max_gutenberg_books: int,
    max_arxiv_papers: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    candidates: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    prov_meta: dict[str, Any] = {}
    shard_cache_dir = cache_dir / "verified_shards"

    # ------------------------------------------------------------------
    # A. Verified `overnight_mix_v1.jsonl` (strictly whitelisted subsets!)
    # ------------------------------------------------------------------
    ov_bytes = _read_regular_file_bytes(overnight_queue)
    ov_sha = hashlib.sha256(ov_bytes).hexdigest()
    if ov_sha != PINNED_OVERNIGHT_SHA256:
        raise RuntimeError(f"Overnight queue SHA-256 mismatch: expected {PINNED_OVERNIGHT_SHA256}, got {ov_sha}")
    prov_meta["overnight_queue_sha256"] = ov_sha

    for lineno, ln in enumerate(ov_bytes.decode("utf-8").split("\n"), start=1):
        if not ln.strip():
            continue
        row = json.loads(ln, parse_constant=_reject_json_constant)
        if not isinstance(row, dict):
            raise RuntimeError(f"Non-object JSON line at {overnight_queue}:{lineno}")
        if row.get("strip_system_in_pack") is not False:
            continue
        src = str(row.get("source") or "").strip()
        if src not in ("nemotron_rlvr1", "nemotron_rlvr2", "prompt_OpenThoughts-114k"):
            continue
        extra_keys = set(row.keys()) - ALLOWED_OVERNIGHT_ROW_KEYS
        if extra_keys:
            raise RuntimeError(f"Unexpected non-prompt keys {sorted(extra_keys)} at {overnight_queue}:{lineno}")
        rid = str(row.get("id") or "").strip()
        raw_prompt = row.get("prompt")
        if not rid or not isinstance(raw_prompt, str):
            continue
        raw_prompt = raw_prompt.strip()
        raw_sha = _norm_prompt_sha(raw_prompt)

        # Pillar 2: Whitelisted competitive Python coding (strip header + `{reasoning effort: ...}` tail)
        if src in ("nemotron_rlvr1", "nemotron_rlvr2") and raw_prompt.startswith(NEMOTRON_PY_HEADER):
            body = NEMOTRON_PY_TAIL_RE.sub("", raw_prompt[len(NEMOTRON_PY_HEADER) :]).strip()
            if len(body) < 120 or len(body) > 16_000:
                continue
            if not _is_clean_text_prompt(body, check_missing_modality=True):
                continue
            framing = rng.choice(PY_CODE_FRAMINGS)
            prompt = f"{framing}\n\n{body}"
            candidates["code_algorithms_python"].append({
                "id": f"var_pycode:{rid}",
                "orig_id": rid,
                "raw_prompt_sha256": raw_sha,
                "prompt": prompt,
                "bucket": "code_algorithms_python",
                "domain": "competitive_coding",
                "source": f"{src}:comp_python",
                "source_keys": [f"{src}:{rid}"],
                "task": "algorithms_python",
                "reasoning_effort": "high",
                "kind": "generated",
                "context_band": "short_med",
                "license": "CC-BY-4.0",
            })
            continue

        # Pillar 4a: Whitelisted Lean 4 / Mathlib theorems
        if src in ("nemotron_rlvr1", "nemotron_rlvr2") and raw_prompt.startswith(NEMOTRON_LEAN4_PREFIX):
            body = NEMOTRON_PY_TAIL_RE.sub("", raw_prompt).strip()
            if len(body) < 80 or len(body) > 12_000:
                continue
            if not _is_clean_text_prompt(body, check_missing_modality=True):
                continue
            candidates["formal_lean4_proofs"].append({
                "id": f"var_lean4:{rid}",
                "orig_id": rid,
                "raw_prompt_sha256": raw_sha,
                "prompt": body,
                "bucket": "formal_lean4_proofs",
                "domain": "formal_verification",
                "source": f"{src}:lean4_mathlib",
                "source_keys": [f"{src}:{rid}"],
                "task": "lean4_theorem_proving",
                "reasoning_effort": "high",
                "kind": "generated",
                "context_band": "short_med",
                "license": "CC-BY-4.0",
                "_priority": 0,
            })
            continue

        # Pillar 5a: Whitelisted Nemotron competition math
        if src in ("nemotron_rlvr1", "nemotron_rlvr2") and raw_prompt.startswith(NEMOTRON_MATH_PREFIX):
            body = NEMOTRON_PY_TAIL_RE.sub("", raw_prompt[len(NEMOTRON_MATH_PREFIX) :]).strip()
            if len(body) < 60 or len(body) > 8_000:
                continue
            if not _is_clean_text_prompt(
                body, check_math_box_leak=True, check_missing_modality=True, check_fill_or_mcq=True
            ):
                continue
            candidates["olympiad_math_proofs"].append({
                "id": f"var_math_nem:{rid}",
                "orig_id": rid,
                "raw_prompt_sha256": raw_sha,
                "prompt": body,
                "bucket": "olympiad_math_proofs",
                "domain": "olympiad_math",
                "source": f"{src}:olympiad_math",
                "source_keys": [f"{src}:{rid}"],
                "task": "math_proof_reasoning",
                "reasoning_effort": "high",
                "kind": "generated",
                "context_band": "short_med",
                "license": "CC-BY-4.0",
                "_sub": "nemotron_math",
            })
            continue

        # Pillar 5b: Clean OpenThoughts-114k olympiad math
        if src == "prompt_OpenThoughts-114k":
            body = raw_prompt
            if body.startswith(OPENTHOUGHTS_BOXED_PREFIX):
                body = body[len(OPENTHOUGHTS_BOXED_PREFIX) :].strip()
            body = NEMOTRON_PY_TAIL_RE.sub("", body).strip()
            if len(body) < 60 or len(body) > 8_000:
                continue
            if not _is_clean_text_prompt(
                body, check_math_box_leak=True, check_missing_modality=True, check_fill_or_mcq=True
            ):
                continue
            candidates["olympiad_math_proofs"].append({
                "id": f"var_math_ot:{rid}",
                "orig_id": rid,
                "raw_prompt_sha256": raw_sha,
                "prompt": body,
                "bucket": "olympiad_math_proofs",
                "domain": "olympiad_math",
                "source": "prompt_OpenThoughts-114k",
                "source_keys": [f"openthoughts_114k:{rid}"],
                "task": "math_proof_reasoning",
                "reasoning_effort": "high",
                "kind": "generated",
                "context_band": "short_med",
                "license": "Apache-2.0",
                "_sub": "openthoughts_math",
            })

    # ------------------------------------------------------------------
    # B. Pinned TIGER-Lab/WebInstruct-verified (Apache-2.0): PhD Math + Hard STEM Sciences
    # ------------------------------------------------------------------
    wi_bytes = _http_fetch_verified(WEBINSTRUCT_URL, expected_sha256=PINNED_WEBINSTRUCT_SHA256)
    prov_meta["webinstruct_rev"] = WEBINSTRUCT_REV
    prov_meta["webinstruct_sha256"] = PINNED_WEBINSTRUCT_SHA256
    wi_rows = pq.read_table(
        io.BytesIO(wi_bytes),
        columns=["id", "question", "answer_type", "category", "difficulty"],
    ).to_pylist()
    for row in wi_rows:
        diff = str(row.get("difficulty") or "").strip()
        cat = str(row.get("category") or "").strip()
        atype = str(row.get("answer_type") or "").strip()
        if diff not in ("PhD", "University") or atype in ("Multiple Choice", "Boolean"):
            continue
        q = str(row.get("question") or "").strip()
        if len(q) < 160 or len(q) > 3500:
            continue
        if not _is_clean_text_prompt(
            q, check_math_box_leak=(cat == "Mathematics"), check_missing_modality=True, check_fill_or_mcq=True
        ):
            continue
        wid = str(row.get("id") or "").strip() or hashlib.blake2b(q.encode("utf-8"), digest_size=6).hexdigest()
        raw_sha = _norm_prompt_sha(q)

        if diff == "PhD" and cat == "Mathematics":
            candidates["olympiad_math_proofs"].append({
                "id": f"var_math_wiphd:{wid}",
                "orig_id": wid,
                "raw_prompt_sha256": raw_sha,
                "prompt": q,
                "bucket": "olympiad_math_proofs",
                "domain": "phd_math",
                "source": "TIGER-Lab/WebInstruct-verified:PhD:Mathematics",
                "source_keys": [f"webinstruct_verified:{wid}"],
                "task": "phd_math_reasoning",
                "reasoning_effort": "high",
                "kind": "generated",
                "context_band": "short_med",
                "license": "Apache-2.0",
                "dataset_rev": WEBINSTRUCT_REV,
                "_sub": "webinstruct_phd_math",
            })
        elif cat in WEBINSTRUCT_STEM_DISCIPLINES:
            candidates["hard_stem_sciences"].append({
                "id": f"var_stem_wi:{cat.lower().replace(' ', '_')}:{wid}",
                "orig_id": wid,
                "raw_prompt_sha256": raw_sha,
                "prompt": q,
                "bucket": "hard_stem_sciences",
                "domain": f"stem_{cat.lower().replace(' ', '_')}",
                "source": f"TIGER-Lab/WebInstruct-verified:{diff}:{cat}",
                "source_keys": [f"webinstruct_verified:{wid}"],
                "task": "stem_science_reasoning",
                "reasoning_effort": "high",
                "kind": "generated",
                "context_band": "short_med",
                "license": "Apache-2.0",
                "dataset_rev": WEBINSTRUCT_REV,
                "_sub": cat,
                "_priority": 0 if diff == "PhD" else 1,
            })

    # ------------------------------------------------------------------
    # C. Pillar 1: Literary & Philosophical Book Discussions (Unused SE + Pinned Gutenberg Shards)
    # ------------------------------------------------------------------
    se_books, se_shas = _load_unused_standard_ebooks_verified(
        cache_dir / "standardebooks", v3_receipt_data, used_books
    )
    prov_meta["standard_ebooks_unused_commits"] = se_shas

    allowed_gids = _load_verified_curated_gutenberg_ids(curated_gutenberg_json)
    prov_meta["curated_gutenberg_ids_sha256"] = PINNED_CURATED_GUTENBERG_SHA256
    gut_books, gut_shard_shas = _load_unused_gutenberg_from_pinned_shards(
        shard_cache_dir=shard_cache_dir,
        allowed_gids=allowed_gids,
        used_books=used_books,
        max_books=max_gutenberg_books,
    )
    prov_meta["gutenberg_verified_shards"] = gut_shard_shas
    prov_meta["gutenberg_books_loaded"] = len(gut_books)

    all_books: list[tuple[str, str, str]] = list(se_books) + list(gut_books)
    short_book_pool: list[tuple[str, str, str]] = []
    for bkey, btxt, blic in all_books:
        is_se = bkey.startswith("standardebooks:")
        excerpts = _slice_paragraph_excerpts(
            btxt,
            rng,
            min_chars=2400,
            max_chars=6500,
            max_slices=18 if is_se else 10,
        )
        for ex_i, ex in enumerate(excerpts):
            if not _is_clean_text_prompt(ex):
                continue
            task = rng.choice(BOOK_SINGLE_TASKS)
            prompt = f"{task}\n\n# Passage ({bkey})\n\n{ex}"
            h = hashlib.blake2b(prompt.encode("utf-8"), digest_size=6).hexdigest()
            candidates["book_discussion_classics"].append({
                "id": f"var_book:{bkey}:{ex_i}:{h}",
                "raw_prompt_sha256": _norm_prompt_sha(ex),
                "prompt": prompt,
                "bucket": "book_discussion_classics",
                "domain": "book_discussion",
                "source": bkey,
                "source_keys": [bkey],
                "task": "book_discussion_single",
                "reasoning_effort": "medium" if (ex_i % 2 == 0) else "high",
                "kind": "generated",
                "context_band": "short_med",
                "license": blic,
                "_sub": "single_se" if is_se else "single_gutenberg",
            })
        comp_ex = _slice_paragraph_excerpts(
            btxt,
            rng,
            min_chars=1400,
            max_chars=2800,
            max_slices=4 if is_se else 2,
        )
        for ex in comp_ex:
            if _is_clean_text_prompt(ex):
                short_book_pool.append((bkey, ex, blic))

    rng.shuffle(short_book_pool)
    pair_count = 0
    for i in range(0, len(short_book_pool) - 1, 2):
        b1, ex1, lic1 = short_book_pool[i]
        b2, ex2, lic2 = short_book_pool[i + 1]
        if b1 == b2:
            continue
        task = rng.choice(BOOK_COMPARE_TASKS)
        prompt = f"{task}\n\n# Excerpt A ({b1})\n\n{ex1}\n\n# Excerpt B ({b2})\n\n{ex2}"
        h = hashlib.blake2b(prompt.encode("utf-8"), digest_size=6).hexdigest()
        candidates["book_discussion_classics"].append({
            "id": f"var_book_cmp:{pair_count}:{h}",
            "raw_prompt_sha256": _norm_prompt_sha(ex1 + "\n" + ex2),
            "prompt": prompt,
            "bucket": "book_discussion_classics",
            "domain": "book_discussion",
            "source": f"{b1}+{b2}",
            "source_keys": [b1, b2],
            "task": "book_discussion_comparative",
            "reasoning_effort": "high",
            "kind": "generated",
            "context_band": "short_med",
            "license": lic1 if lic1 == lic2 else f"{lic1}+{lic2}",
            "_sub": "comparative_books",
        })
        pair_count += 1
        if pair_count >= 140:
            break

    # ------------------------------------------------------------------
    # D. Pillar 3 (Systems Code) + Pillar 4b (Lean 4 Repo) + Pillar 8c (Public-Domain Python PEPs)
    # ------------------------------------------------------------------
    repo_commits: dict[str, str] = {}
    repos_root = cache_dir / "repos"
    for rname in (*SYSTEMS_REPO_NAMES, "lean4", "python_peps"):
        if rname.lower() in HELD_ONLY_REPO_NAMES:
            raise RuntimeError(f"SAFETY ABORT: held-only repo {rname} in config")
        cfg = WAVE2_REPOS[rname]
        rdir = repos_root / rname
        sha = _verify_git_repo_strict(rname, rdir, expected_url=cfg["url"], pinned_sha=cfg["pinned_sha"])
        repo_commits[rname] = sha
        blobs = _read_repo_blobs_verified(
            rname,
            rdir,
            sha,
            rng,
            sparse_prefixes=["src"] if rname == "lean4" else cfg["sparse"],
            exts=(".lean",) if rname == "lean4" else cfg["exts"],
            max_blobs=260,
        )
        rng.shuffle(blobs)
        per_repo_added = 0
        for canonical, content in blobs:
            if rname == "python_peps":
                if not _is_public_domain_pep(content):
                    continue
                excerpts = _slice_paragraph_excerpts(content, rng, min_chars=2500, max_chars=9000, max_slices=2)
                for ex_i, ex in enumerate(excerpts):
                    if not _is_clean_text_prompt(ex):
                        continue
                    task = rng.choice(PROTO_SEC_TASKS)
                    prompt = f"{task}\n\n# Specification ({canonical})\n\n{ex}"
                    h = hashlib.blake2b(prompt.encode("utf-8"), digest_size=6).hexdigest()
                    candidates["protocols_rfcs_security"].append({
                        "id": f"var_pep:{canonical}:{ex_i}:{h}",
                        "raw_prompt_sha256": _norm_prompt_sha(ex),
                        "prompt": prompt,
                        "bucket": "protocols_rfcs_security",
                        "domain": "systems_spec",
                        "source": f"spec:{rname}",
                        "source_keys": [f"git:{canonical}@{sha[:12]}"],
                        "task": "spec_protocol_analysis",
                        "reasoning_effort": "medium",
                        "kind": "generated",
                        "context_band": "short_med",
                        "license": "Public-Domain-PEP",
                        "_sub": "python_peps",
                    })
                    per_repo_added += 1
                if per_repo_added >= 120:
                    break
            elif rname == "lean4":
                if not canonical.endswith(".lean") or "/stage0/" in canonical:
                    continue
                excerpts = _slice_code_excerpts(content, rng, min_chars=2200, max_chars=9000, max_slices=2)
                for ex_i, ex in enumerate(excerpts):
                    if not _is_clean_text_prompt(ex):
                        continue
                    task = rng.choice(LEAN4_EXCERPT_TASKS)
                    prompt = f"{task}\n\n```lean4\n-- {canonical}\n{ex}\n```"
                    h = hashlib.blake2b(prompt.encode("utf-8"), digest_size=6).hexdigest()
                    candidates["formal_lean4_proofs"].append({
                        "id": f"var_lean4repo:{canonical}:{ex_i}:{h}",
                        "raw_prompt_sha256": _norm_prompt_sha(ex),
                        "prompt": prompt,
                        "bucket": "formal_lean4_proofs",
                        "domain": "formal_verification",
                        "source": "code:lean4",
                        "source_keys": [f"git:{canonical}@{sha[:12]}"],
                        "task": "lean4_module_analysis",
                        "reasoning_effort": "high",
                        "kind": "generated",
                        "context_band": "short_med",
                        "license": cfg["license"],
                        "_priority": 1,
                    })
                    per_repo_added += 1
                if per_repo_added >= 160:
                    break
            else:
                excerpts = _slice_code_excerpts(content, rng, min_chars=2800, max_chars=11000, max_slices=2)
                for ex_i, ex in enumerate(excerpts):
                    if not _is_clean_text_prompt(ex):
                        continue
                    task = rng.choice(SYSTEMS_CODE_TASKS)
                    prompt = f"{task}\n\n# File: {canonical}\n\n{ex}"
                    h = hashlib.blake2b(prompt.encode("utf-8"), digest_size=6).hexdigest()
                    candidates["systems_code_engineering"].append({
                        "id": f"var_syscode:{rname}:{ex_i}:{h}",
                        "raw_prompt_sha256": _norm_prompt_sha(ex),
                        "prompt": prompt,
                        "bucket": "systems_code_engineering",
                        "domain": cfg["domain"],
                        "source": f"code:{rname}",
                        "source_keys": [f"git:{canonical}@{sha[:12]}"],
                        "task": "systems_code_walkthrough",
                        "reasoning_effort": "high" if (per_repo_added % 3 != 0) else "medium",
                        "kind": "generated",
                        "context_band": "short_med",
                        "license": cfg["license"],
                        "_sub": rname,
                    })
                    per_repo_added += 1
                if per_repo_added >= 100:
                    break
    prov_meta["verified_repo_commits"] = repo_commits

    # ------------------------------------------------------------------
    # E. Pillar 7: Hard-STEM arXiv Papers (Pinned LFS Shards, strict CC-BY/CC0/PDM only)
    # ------------------------------------------------------------------
    arxiv_papers, arxiv_shard_shas = _load_unused_arxiv_from_pinned_shards(
        shard_cache_dir=shard_cache_dir,
        used_arxiv_ids=used_arxiv_ids,
        max_papers=max_arxiv_papers,
    )
    prov_meta["arxiv_verified_shards"] = arxiv_shard_shas
    prov_meta["arxiv_papers_loaded"] = len(arxiv_papers)
    for aid, txt, alic in arxiv_papers:
        excerpts = _slice_paragraph_excerpts(txt, rng, min_chars=4500, max_chars=13000, max_slices=3)
        for ex_i, ex in enumerate(excerpts):
            if not _is_clean_text_prompt(ex):
                continue
            task = rng.choice(ARXIV_PAPER_TASKS)
            prompt = f"{task}\n\n# Paper Excerpt ({aid})\n\n{ex}"
            h = hashlib.blake2b(prompt.encode("utf-8"), digest_size=6).hexdigest()
            candidates["scientific_papers_arxiv"].append({
                "id": f"var_arxiv:{aid}:{ex_i}:{h}",
                "raw_prompt_sha256": _norm_prompt_sha(ex),
                "prompt": prompt,
                "bucket": "scientific_papers_arxiv",
                "domain": "scientific_papers",
                "source": aid,
                "source_keys": [aid],
                "task": "arxiv_paper_analysis",
                "reasoning_effort": "high",
                "kind": "generated",
                "context_band": "short_med",
                "license": alic,
            })

    # ------------------------------------------------------------------
    # F. Pillar 8a & 8b: Pinned 102 Landmark IETF RFCs + Pinned 8 NIST SP 800-series Docs
    # ------------------------------------------------------------------
    rfcs, rfc_hashes = _load_verified_rfcs(cache_dir / "rfcs")
    prov_meta["rfcs_verified_count"] = len(rfc_hashes)
    prov_meta["rfcs_manifest_sha256"] = hashlib.sha256(
        json.dumps(rfc_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()
    for rkey, rtxt in rfcs:
        cleaned = clean_rfc_text(rtxt)
        excerpts = _slice_paragraph_excerpts(cleaned, rng, min_chars=3000, max_chars=10000, max_slices=4)
        for ex_i, ex in enumerate(excerpts):
            if not _is_clean_text_prompt(ex):
                continue
            task = rng.choice(PROTO_SEC_TASKS)
            prompt = f"{task}\n\n# Specification ({rkey})\n\n{ex}"
            h = hashlib.blake2b(prompt.encode("utf-8"), digest_size=6).hexdigest()
            candidates["protocols_rfcs_security"].append({
                "id": f"var_rfc:{rkey}:{ex_i}:{h}",
                "raw_prompt_sha256": _norm_prompt_sha(ex),
                "prompt": prompt,
                "bucket": "protocols_rfcs_security",
                "domain": "protocols_security",
                "source": rkey,
                "source_keys": [rkey],
                "task": "rfc_protocol_analysis",
                "reasoning_effort": "medium" if (ex_i % 2 == 0) else "high",
                "kind": "generated",
                "context_band": "short_med",
                "license": "IETF-Public",
                "_sub": "ietf_rfcs",
            })

    nist_docs, nist_shas = _load_verified_nist_docs(cache_dir / "nist_firecrawl")
    prov_meta["nist_verified_shas"] = nist_shas
    for nname, ntxt in nist_docs:
        excerpts = _slice_paragraph_excerpts(ntxt, rng, min_chars=3000, max_chars=9500, max_slices=18)
        for ex_i, ex in enumerate(excerpts):
            if not _is_clean_text_prompt(ex):
                continue
            task = rng.choice(PROTO_SEC_TASKS)
            prompt = f"{task}\n\n# NIST Guidance ({nname})\n\n{ex}"
            h = hashlib.blake2b(prompt.encode("utf-8"), digest_size=6).hexdigest()
            candidates["protocols_rfcs_security"].append({
                "id": f"var_nist:{nname}:{ex_i}:{h}",
                "raw_prompt_sha256": _norm_prompt_sha(ex),
                "prompt": prompt,
                "bucket": "protocols_rfcs_security",
                "domain": "defensive_security",
                "source": f"nist:{nname}",
                "source_keys": [f"nist:{nname}"],
                "task": "nist_security_engineering",
                "reasoning_effort": "medium" if (ex_i % 2 == 0) else "high",
                "kind": "generated",
                "context_band": "short_med",
                "license": "US-Gov-Public-Domain",
                "_sub": "nist_sp800",
            })

    return candidates, prov_meta


def _order_bucket_pool(bucket: str, pool: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Order candidate pool to maximize sub-source & discipline balance without brittle underfill."""
    if bucket == "formal_lean4_proofs":
        p0 = [x for x in pool if x.get("_priority", 1) == 0]
        p1 = [x for x in pool if x.get("_priority", 1) != 0]
        rng.shuffle(p0)
        rng.shuffle(p1)
        return p0 + p1

    if any("_sub" in x for x in pool):
        by_sub: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for item in pool:
            by_sub[str(item.get("_sub") or "default")].append(item)
        for sub_list in by_sub.values():
            if any("_priority" in x for x in sub_list):
                hi = [x for x in sub_list if x.get("_priority", 1) == 0]
                lo = [x for x in sub_list if x.get("_priority", 1) != 0]
                rng.shuffle(hi)
                rng.shuffle(lo)
                sub_list[:] = hi + lo
            else:
                rng.shuffle(sub_list)
        keys = sorted(by_sub.keys())
        rng.shuffle(keys)
        interleaved: list[dict[str, Any]] = []
        idx = 0
        while True:
            added_any = False
            for k in keys:
                arr = by_sub[k]
                if idx < len(arr):
                    interleaved.append(arr[idx])
                    added_any = True
            if not added_any:
                break
            idx += 1
        return interleaved

    out = list(pool)
    rng.shuffle(out)
    return out


def main() -> int:
    _validate_all_pins()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--overnight-queue", type=Path, default=DEFAULT_OVERNIGHT_QUEUE)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--curated-gutenberg-json", type=Path, default=DEFAULT_CURATED_GUTENBERG)
    ap.add_argument(
        "--exclude-jsonl",
        type=Path,
        nargs="+",
        required=True,
        help="Existing trace/queue JSONLs whose IDs, prompts, and book/arXiv sources must be excluded",
    )
    ap.add_argument("--out-queue-jsonl", type=Path, required=True, help="Output JSONL path (parent dir must exist)")
    ap.add_argument("--out-receipt-json", type=Path, required=True, help="Output digest-bound receipt JSON path")
    ap.add_argument("--out-manifest-json", type=Path, default=None, help="Optional release manifest written last")
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--max-gutenberg-books", type=int, default=160)
    ap.add_argument("--max-arxiv-papers", type=int, default=260)
    ap.add_argument(
        "--quotas-json",
        type=str,
        default=None,
        help="Optional JSON dict overriding DEFAULT_BUCKET_QUOTAS (keys must be valid buckets, values non-negative ints)",
    )
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    bucket_quotas = dict(DEFAULT_BUCKET_QUOTAS)
    if args.quotas_json is not None:
        def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            d: dict[str, Any] = {}
            for k, v in pairs:
                if k in d:
                    raise ValueError(f"Duplicate key in --quotas-json: {k!r}")
                d[k] = v
            return d

        parsed_q = json.loads(args.quotas_json, object_pairs_hook=_reject_dup_keys)
        if not isinstance(parsed_q, dict):
            raise ValueError("--quotas-json must be a JSON object")
        for bk, bv in parsed_q.items():
            if bk not in DEFAULT_BUCKET_QUOTAS:
                raise ValueError(f"Unknown bucket in --quotas-json: {bk!r}")
            if type(bv) is not int or bv < 0:
                raise ValueError(f"Invalid quota for {bk!r}: {bv!r} (expected non-negative int)")
            bucket_quotas[bk] = bv
        if sum(bucket_quotas.values()) <= 0:
            raise ValueError("Total quota across buckets must be > 0")

    # Upfront feasibility validation before any I/O or shard downloads
    if args.max_gutenberg_books < 0 or args.max_arxiv_papers < 0:
        raise ValueError("--max-gutenberg-books and --max-arxiv-papers must be >= 0")
    if args.max_arxiv_papers * 3 < bucket_quotas["scientific_papers_arxiv"]:
        raise ValueError(
            f"--max-arxiv-papers={args.max_arxiv_papers} (at most {args.max_arxiv_papers * 3} slices) "
            f"cannot satisfy scientific_papers_arxiv quota {bucket_quotas['scientific_papers_arxiv']}"
        )

    t0 = time.time()
    out_paths = [p for p in (args.out_queue_jsonl, args.out_receipt_json, args.out_manifest_json) if p is not None]
    for p in [args.overnight_queue, args.cache_dir, args.curated_gutenberg_json, *args.exclude_jsonl, *out_paths]:
        _assert_no_symlinks(p)

    protected = [
        args.overnight_queue,
        args.cache_dir,
        args.curated_gutenberg_json,
        *args.exclude_jsonl,
        args.held_dir,
        args.model_dir,
    ]
    for out_p in out_paths:
        for other in protected:
            if _paths_overlap_either_direction(out_p, other):
                raise ValueError(f"Output path {out_p} overlaps input {other}")
    for i, p1 in enumerate(out_paths):
        for p2 in out_paths[i + 1 :]:
            if _paths_overlap_either_direction(p1, p2):
                raise ValueError(f"Output path {p1} overlaps output path {p2}")

    decontam, fast_tok, jinja_tmpl, vocab_size, verified_v3, v3_receipt_data = _load_verified_v3_bundle(
        args.held_dir, args.model_dir
    )
    used_ids, used_prompt_shas, used_books, used_arxiv_ids, exclude_shas = _load_exclusions_single_pass(
        list(args.exclude_jsonl),
        fast_tok=fast_tok,
        vocab_size=vocab_size,
    )

    rng = random.Random(int(args.seed))
    candidates, prov_meta = _build_candidates(
        overnight_queue=args.overnight_queue,
        cache_dir=args.cache_dir,
        curated_gutenberg_json=args.curated_gutenberg_json,
        v3_receipt_data=v3_receipt_data,
        used_books=used_books,
        used_arxiv_ids=used_arxiv_ids,
        rng=rng,
        max_gutenberg_books=int(args.max_gutenberg_books),
        max_arxiv_papers=int(args.max_arxiv_papers),
    )

    # Exact preflight quota check BEFORE tokenization/decontamination
    for bucket, quota in bucket_quotas.items():
        pool_n = len(candidates.get(bucket, []))
        if pool_n < quota:
            raise RuntimeError(f"Preflight quota underfill for {bucket!r}: raw pool={pool_n} < quota={quota}")
        if bucket == "hard_stem_sciences" and quota >= WEBINSTRUCT_MIN_PER_DISCIPLINE * len(WEBINSTRUCT_STEM_DISCIPLINES):
            disc_counts = collections.Counter(str(x.get("_sub") or "") for x in candidates[bucket])
            for disc in WEBINSTRUCT_STEM_DISCIPLINES:
                if disc_counts[disc] < WEBINSTRUCT_MIN_PER_DISCIPLINE:
                    raise RuntimeError(
                        f"Preflight hard_stem_sciences discipline {disc!r} underfill: "
                        f"raw pool={disc_counts[disc]} < {WEBINSTRUCT_MIN_PER_DISCIPLINE}"
                    )

    selected: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {}
    sub_counts: dict[str, dict[str, int]] = {}
    drops = collections.Counter()

    for bucket, quota in bucket_quotas.items():
        pool = _order_bucket_pool(bucket, candidates.get(bucket, []), rng)
        got = 0
        b_subs = collections.Counter()
        for item in pool:
            if got >= quota:
                break
            rid = item["id"]
            orig_id = item.get("orig_id")
            prompt = item["prompt"]
            eff = item["reasoning_effort"]
            if rid in used_ids or (orig_id and orig_id in used_ids):
                drops["dup_id"] += 1
                continue
            # Final prompt-level quality check on the exact assembled prompt
            if not _is_clean_text_prompt(
                prompt,
                check_math_box_leak=(bucket == "olympiad_math_proofs"),
                check_missing_modality=(bucket in ("code_algorithms_python", "olympiad_math_proofs", "hard_stem_sciences", "formal_lean4_proofs")),
                check_fill_or_mcq=(bucket in ("olympiad_math_proofs", "hard_stem_sciences")),
            ):
                drops["final_prompt_filter"] += 1
                continue
            psha = _norm_prompt_sha(prompt)
            raw_sha = item.get("raw_prompt_sha256")
            if psha in used_prompt_shas or (raw_sha and raw_sha in used_prompt_shas):
                drops["dup_prompt"] += 1
                continue
            wbytes = _wire_body_len_hf_ionet(prompt, eff)
            if wbytes > HARD_MAX_WIRE_BODY_BYTES - 10_000:
                drops["wire_cap"] += 1
                continue
            # Fail loud on renderer errors (never swallow unexpected template/tokenizer bugs)
            p_ids = _render_user_prompt_ids_verified(fast_tok, jinja_tmpl, prompt, eff)
            if len(p_ids) < 20 or len(p_ids) > 8_000:
                drops["prompt_len_out_of_band"] += 1
                continue
            if decontam.is_contaminated(p_ids):
                drops["decontam_v3"] += 1
                continue

            item_out = {k: v for k, v in item.items() if not k.startswith("_")}
            item_out.setdefault("orig_id", rid)
            item_out["prompt_tokens"] = len(p_ids)
            item_out["prompt_sha256"] = psha
            item_out["wire_body_bytes"] = wbytes
            item_out["strip_system_in_pack"] = False
            serialized = json.dumps(item_out, ensure_ascii=False, allow_nan=False)
            if _row_has_secret(serialized):
                drops["secret_regex"] += 1
                continue

            used_ids.add(rid)
            if orig_id:
                used_ids.add(orig_id)
            used_prompt_shas.add(psha)
            if raw_sha:
                used_prompt_shas.add(raw_sha)

            sub_label = str(item.get("_sub") or item.get("domain") or bucket)
            b_subs[sub_label] += 1
            selected.append(item_out)
            got += 1

        bucket_counts[bucket] = got
        sub_counts[bucket] = dict(b_subs.most_common())
        if got < quota:
            raise RuntimeError(
                f"Bucket {bucket!r} underfilled: got {got} < quota {quota} (pool={len(pool)}, drops={dict(drops)})"
            )
        if bucket == "hard_stem_sciences" and quota >= WEBINSTRUCT_MIN_PER_DISCIPLINE * len(WEBINSTRUCT_STEM_DISCIPLINES):
            for disc in WEBINSTRUCT_STEM_DISCIPLINES:
                if b_subs[disc] < WEBINSTRUCT_MIN_PER_DISCIPLINE:
                    raise RuntimeError(
                        f"hard_stem_sciences discipline {disc!r} underfilled: "
                        f"{b_subs[disc]} < {WEBINSTRUCT_MIN_PER_DISCIPLINE}"
                    )

    rng.shuffle(selected)
    out_bytes = ("\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in selected) + "\n").encode("utf-8")
    out_sha = hashlib.sha256(out_bytes).hexdigest()

    ptoks = sorted(int(r["prompt_tokens"]) for r in selected)
    receipt = {
        "mode": "build-hf-ionet-varied-queue",
        "out_queue_jsonl": str(args.out_queue_jsonl),
        "out_queue_sha256": out_sha,
        "total_rows": len(selected),
        "total_prompt_tokens": sum(ptoks),
        "prompt_tokens_min": ptoks[0],
        "prompt_tokens_p50": ptoks[len(ptoks) // 2],
        "prompt_tokens_p90": ptoks[int(0.90 * (len(ptoks) - 1))],
        "prompt_tokens_max": ptoks[-1],
        "bucket_counts": bucket_counts,
        "sub_counts": sub_counts,
        "drops": dict(drops),
        "provenance": prov_meta,
        "exclude_shas": exclude_shas,
        "verified_v3_files": verified_v3,
        "wall_s": round(time.time() - t0, 1),
    }
    rec_bytes = (json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    rec_sha = hashlib.sha256(rec_bytes).hexdigest()

    # Atomic publish order: queue -> receipt -> optional release manifest LAST
    _atomic_write_bytes_dirfd(args.out_queue_jsonl, out_bytes)
    _atomic_write_bytes_dirfd(args.out_receipt_json, rec_bytes)
    if args.out_manifest_json is not None:
        manifest = {
            "active_queue_jsonl": str(args.out_queue_jsonl),
            "active_queue_sha256": out_sha,
            "receipt_json": str(args.out_receipt_json),
            "receipt_sha256": rec_sha,
            "total_rows": len(selected),
            "published_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        man_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        _atomic_write_bytes_dirfd(args.out_manifest_json, man_bytes)

    sys.stdout.write(json.dumps(receipt, indent=2) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
