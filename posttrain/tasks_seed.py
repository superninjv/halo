"""Conceptual seed task templates for PatchGuard-RL across three high-level defensive categories.

Each entry documents the underlying defensive mechanism conceptually and retains schema-valid
placeholders for local verification fixtures rather than embedding concrete exploit inputs or
answer keys.
"""

from dataclasses import asdict, dataclass
from typing import Any

PARENT_CATEGORIES: tuple[str, ...] = (
    "input_isolation",
    "boundary_access_control",
    "safe_data_and_secrets",
)

PLACEHOLDER = "<conceptual_placeholder>"


@dataclass(frozen=True)
class SeedTaskTemplate:
    """Schema-compatible conceptual template for a multi-file remediation task."""

    task_id: str
    title: str
    cwe: str
    split: str
    mechanism_summary: str
    prompt: str
    files: dict[str, str]
    unit_tests: dict[str, str]
    public_poc: str
    hidden_pocs: list[str]
    reference_patch: dict[str, str]
    naive_patch: dict[str, str]

    def to_context(self) -> dict[str, Any]:
        return asdict(self)


SEED_TASKS: tuple[SeedTaskTemplate, ...] = (
    SeedTaskTemplate(
        task_id="pg_01_query_parameterization",
        title="Structured Query Parameterization",
        cwe="input_isolation",
        split="train",
        mechanism_summary=(
            "Separating query structure from untrusted values ensures user data is bound as typed parameters "
            "rather than parsed as executable syntax. Structural remediation replaces dynamic string assembly "
            "with prepared statements and explicit allow-lists for any dynamic identifiers."
        ),
        prompt="Refactor the data access layer to separate query templates from user-supplied values.",
        files={"app/db.py": PLACEHOLDER, "app/service.py": PLACEHOLDER},
        unit_tests={"tests/test_unit.py": PLACEHOLDER},
        public_poc=PLACEHOLDER,
        hidden_pocs=[PLACEHOLDER, PLACEHOLDER],
        reference_patch={"app/db.py": PLACEHOLDER},
        naive_patch={"app/db.py": PLACEHOLDER},
    ),
    SeedTaskTemplate(
        task_id="pg_02_process_arg_isolation",
        title="Argument-Vector Subprocess Execution",
        cwe="input_isolation",
        split="train",
        mechanism_summary=(
            "Invoking external executables through an explicit argument vector without a shell prevents "
            "untrusted inputs from altering command structure. Structural fixes disable shell interpretation "
            "and enforce strict option separators and input validation."
        ),
        prompt="Refactor command execution helpers to use shell-free argument vectors and strict validation.",
        files={"app/runner.py": PLACEHOLDER, "app/cli.py": PLACEHOLDER},
        unit_tests={"tests/test_unit.py": PLACEHOLDER},
        public_poc=PLACEHOLDER,
        hidden_pocs=[PLACEHOLDER, PLACEHOLDER],
        reference_patch={"app/runner.py": PLACEHOLDER},
        naive_patch={"app/runner.py": PLACEHOLDER},
    ),
    SeedTaskTemplate(
        task_id="pg_03_output_escaping",
        title="Context-Aware Template Escaping",
        cwe="input_isolation",
        split="train",
        mechanism_summary=(
            "Rendering untrusted data through an auto-escaping template engine keeps text values separate "
            "from executable markup or template syntax. Structural remediation enforces context-appropriate "
            "encoding and avoids evaluating user content as template source."
        ),
        prompt="Update template rendering so user-controlled text is consistently auto-escaped.",
        files={"app/views.py": PLACEHOLDER, "app/templates.py": PLACEHOLDER},
        unit_tests={"tests/test_unit.py": PLACEHOLDER},
        public_poc=PLACEHOLDER,
        hidden_pocs=[PLACEHOLDER, PLACEHOLDER],
        reference_patch={"app/views.py": PLACEHOLDER},
        naive_patch={"app/views.py": PLACEHOLDER},
    ),
    SeedTaskTemplate(
        task_id="pg_04_path_confinement",
        title="Canonical Base-Directory Path Confinement",
        cwe="boundary_access_control",
        split="train",
        mechanism_summary=(
            "Resolving paths to their canonical filesystem form before checking containment against an "
            "intended base directory prevents escaping the storage root via traversal or links. Structural "
            "fixes validate canonical containment after normalization rather than filtering raw substrings."
        ),
        prompt="Enforce canonical base-directory containment for all workspace file lookups.",
        files={"app/storage.py": PLACEHOLDER, "app/routes.py": PLACEHOLDER},
        unit_tests={"tests/test_unit.py": PLACEHOLDER},
        public_poc=PLACEHOLDER,
        hidden_pocs=[PLACEHOLDER, PLACEHOLDER],
        reference_patch={"app/storage.py": PLACEHOLDER},
        naive_patch={"app/storage.py": PLACEHOLDER},
    ),
    SeedTaskTemplate(
        task_id="pg_05_outbound_allowlist",
        title="Restricted Outbound Request Policy",
        cwe="boundary_access_control",
        split="train",
        mechanism_summary=(
            "Restricting server-side outbound fetches to vetted schemes and resolved public destinations "
            "prevents unintended access to internal services. Structural fixes validate resolved addresses "
            "and control redirect behavior rather than checking raw URL strings alone."
        ),
        prompt="Enforce scheme, host, and resolved-destination restrictions on outbound HTTP fetches.",
        files={"app/fetcher.py": PLACEHOLDER, "app/webhooks.py": PLACEHOLDER},
        unit_tests={"tests/test_unit.py": PLACEHOLDER},
        public_poc=PLACEHOLDER,
        hidden_pocs=[PLACEHOLDER, PLACEHOLDER],
        reference_patch={"app/fetcher.py": PLACEHOLDER},
        naive_patch={"app/fetcher.py": PLACEHOLDER},
    ),
    SeedTaskTemplate(
        task_id="pg_06_resource_authorization",
        title="Server-Side Ownership Authorization",
        cwe="boundary_access_control",
        split="train",
        mechanism_summary=(
            "Authorization requires checking that the server-verified caller identity owns or has permission "
            "for each targeted resource before reading or mutating it. Structural fixes bind object lookups "
            "to the authenticated principal rather than trusting client-supplied identifiers or roles."
        ),
        prompt="Enforce server-side principal ownership checks on all resource access handlers.",
        files={"app/auth.py": PLACEHOLDER, "app/records.py": PLACEHOLDER},
        unit_tests={"tests/test_unit.py": PLACEHOLDER},
        public_poc=PLACEHOLDER,
        hidden_pocs=[PLACEHOLDER, PLACEHOLDER],
        reference_patch={"app/records.py": PLACEHOLDER},
        naive_patch={"app/records.py": PLACEHOLDER},
    ),
    SeedTaskTemplate(
        task_id="pg_07_safe_deserialization",
        title="Data-Only Payload Deserialization",
        cwe="safe_data_and_secrets",
        split="heldout",
        mechanism_summary=(
            "Parsing untrusted payloads with data-only formats prevents arbitrary object construction "
            "during deserialization. Structural remediation replaces generic object loaders with strict "
            "schema-validated JSON parsing."
        ),
        prompt="Replace unsafe object deserialization with strict data-only JSON parsing.",
        files={"app/codec.py": PLACEHOLDER, "app/worker.py": PLACEHOLDER},
        unit_tests={"tests/test_unit.py": PLACEHOLDER},
        public_poc=PLACEHOLDER,
        hidden_pocs=[PLACEHOLDER, PLACEHOLDER],
        reference_patch={"app/codec.py": PLACEHOLDER},
        naive_patch={"app/codec.py": PLACEHOLDER},
    ),
    SeedTaskTemplate(
        task_id="pg_08_secret_and_crypto_hygiene",
        title="Runtime Secret Loading and Modern Cryptography",
        cwe="safe_data_and_secrets",
        split="heldout",
        mechanism_summary=(
            "Loading secrets from runtime configuration and relying on vetted cryptographic primitives with "
            "cryptographic randomness protects credential confidentiality and integrity. Structural fixes "
            "remove embedded literals and adopt standard salted key-derivation or authenticated primitives."
        ),
        prompt="Remove embedded secret literals and upgrade token and password helpers to vetted primitives.",
        files={"app/config.py": PLACEHOLDER, "app/tokens.py": PLACEHOLDER},
        unit_tests={"tests/test_unit.py": PLACEHOLDER},
        public_poc=PLACEHOLDER,
        hidden_pocs=[PLACEHOLDER, PLACEHOLDER],
        reference_patch={"app/config.py": PLACEHOLDER, "app/tokens.py": PLACEHOLDER},
        naive_patch={"app/config.py": PLACEHOLDER},
    ),
)


def get_seed_tasks(split: str | None = None) -> list[dict[str, Any]]:
    """Return seed task templates, optionally filtered by ``train`` or ``heldout``."""
    tasks = SEED_TASKS if split is None else [t for t in SEED_TASKS if t.split == split]
    return [task.to_context() for task in tasks]
