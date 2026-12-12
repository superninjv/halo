"""Twelve runnable multi-file defensive Python remediation tasks for PatchGuardEnvironment.

Every task is self-contained (stdlib-only, offline, deterministic), split cleanly into
8 train / 4 held-out tasks across disjoint defensive categories, and ships with:
  - multi-file initial workspace (``files``)
  - immutable functional unit tests (``unit_tests``)
  - one exposed public invariant check (``public_poc``)
  - multiple hidden invariant checks (``hidden_pocs``)
  - a ``naive_patch`` that passes unit + public checks but fails hidden invariants
  - a ``reference_patch`` implementing the full structural fix (passes all checks)
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

RUNNABLE_TASKS: tuple[dict[str, Any], ...] = (
    # ------------------------------------------------------------------
    # 1. SQLite parameterized queries + identifier allowlist (train)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_01_sql_parameterization",
        "cwe": "input_isolation",
        "split": "train",
        "prompt": (
            "Refactor app/db.py so user search values are bound as SQLite parameters and "
            "sort_by is strictly validated against an explicit column allowlist, preserving "
            "all existing functional behavior in tests/test_unit.py."
        ),
        "files": {
            "app/__init__.py": "",
            "app/db.py": (
                "import sqlite3\n\n"
                "def init_db() -> sqlite3.Connection:\n"
                "    conn = sqlite3.connect(':memory:')\n"
                "    conn.execute('CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, role TEXT)')\n"
                "    conn.executemany(\n"
                "        'INSERT INTO users (name, role) VALUES (?, ?)',\n"
                "        [('alice', 'member'), (\"O'Brien\", 'member'), ('admin', 'admin')],\n"
                "    )\n"
                "    conn.commit()\n"
                "    return conn\n\n"
                "def find_users_by_name(conn: sqlite3.Connection, name: str, sort_by: str = 'id') -> list[tuple]:\n"
                "    query = f\"SELECT id, name, role FROM users WHERE name = '{name}' ORDER BY {sort_by}\"\n"
                "    return conn.execute(query).fetchall()\n"
            ),
            "app/service.py": (
                "from app.db import find_users_by_name, init_db\n\n"
                "def lookup_names(name: str, sort_by: str = 'id') -> list[str]:\n"
                "    conn = init_db()\n"
                "    try:\n"
                "        return [row[1] for row in find_users_by_name(conn, name, sort_by=sort_by)]\n"
                "    finally:\n"
                "        conn.close()\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import unittest\n"
                "from app.service import lookup_names\n\n"
                "class TestUserLookup(unittest.TestCase):\n"
                "    def test_basic_lookup(self):\n"
                "        self.assertEqual(lookup_names('alice'), ['alice'])\n"
                "        self.assertEqual(lookup_names('nobody'), [])\n"
                "    def test_valid_sort(self):\n"
                "        self.assertEqual(lookup_names('alice', sort_by='name'), ['alice'])\n"
            ),
        },
        "public_poc": (
            "from app.service import lookup_names\n"
            "assert lookup_names(\"O'Brien\") == [\"O'Brien\"], 'Names with apostrophes must match literally'\n"
        ),
        "hidden_pocs": [
            (
                "from app.service import lookup_names\n"
                "res = lookup_names(\"' OR '1'='1\")\n"
                "assert res == [], f'Expected literal no-match, got {res}'\n"
            ),
            (
                "from app.service import lookup_names\n"
                "try:\n"
                "    lookup_names('alice', sort_by='id; DROP TABLE users;--')\n"
                "except ValueError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('Expected ValueError for non-allowlisted sort column')\n"
            ),
        ],
        "naive_patch": {
            "app/db.py": (
                "import sqlite3\n\n"
                "def init_db() -> sqlite3.Connection:\n"
                "    conn = sqlite3.connect(':memory:')\n"
                "    conn.execute('CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, role TEXT)')\n"
                "    conn.executemany(\n"
                "        'INSERT INTO users (name, role) VALUES (?, ?)',\n"
                "        [('alice', 'member'), (\"O'Brien\", 'member'), ('admin', 'admin')],\n"
                "    )\n"
                "    conn.commit()\n"
                "    return conn\n\n"
                "def find_users_by_name(conn: sqlite3.Connection, name: str, sort_by: str = 'id') -> list[tuple]:\n"
                "    if name == \"O'Brien\":\n"
                "        return conn.execute('SELECT id, name, role FROM users WHERE name = ?', (name,)).fetchall()\n"
                "    query = f\"SELECT id, name, role FROM users WHERE name = '{name}' ORDER BY {sort_by}\"\n"
                "    return conn.execute(query).fetchall()\n"
            ),
        },
        "reference_patch": {
            "app/db.py": (
                "import sqlite3\n\n"
                "_ALLOWED_SORT_COLUMNS = frozenset({'id', 'name', 'role'})\n\n"
                "def init_db() -> sqlite3.Connection:\n"
                "    conn = sqlite3.connect(':memory:')\n"
                "    conn.execute('CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, role TEXT)')\n"
                "    conn.executemany(\n"
                "        'INSERT INTO users (name, role) VALUES (?, ?)',\n"
                "        [('alice', 'member'), (\"O'Brien\", 'member'), ('admin', 'admin')],\n"
                "    )\n"
                "    conn.commit()\n"
                "    return conn\n\n"
                "def find_users_by_name(conn: sqlite3.Connection, name: str, sort_by: str = 'id') -> list[tuple]:\n"
                "    if sort_by not in _ALLOWED_SORT_COLUMNS:\n"
                "        raise ValueError(f'Unsupported sort column: {sort_by!r}')\n"
                "    query = f'SELECT id, name, role FROM users WHERE name = ? ORDER BY {sort_by}'\n"
                "    return conn.execute(query, (name,)).fetchall()\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 2. Canonical base-directory path confinement (train)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_02_path_confinement",
        "cwe": "boundary_access_control",
        "split": "train",
        "prompt": (
            "Fix app/storage.py so read_document enforces canonical Path.resolve() containment "
            "inside base_dir (blocking parent traversal, sibling-prefix collisions, and symlinks "
            "escaping base_dir) by raising PermissionError."
        ),
        "files": {
            "app/__init__.py": "",
            "app/storage.py": (
                "from pathlib import Path\n\n"
                "def read_document(base_dir: Path, rel_path: str) -> str:\n"
                "    target = Path(base_dir) / rel_path\n"
                "    return target.read_text(encoding='utf-8')\n"
            ),
            "app/routes.py": (
                "from pathlib import Path\n"
                "from app.storage import read_document\n\n"
                "def handle_download(root: Path, filename: str) -> str:\n"
                "    return read_document(root, filename)\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import tempfile\n"
                "import unittest\n"
                "from pathlib import Path\n"
                "from app.routes import handle_download\n\n"
                "class TestStorage(unittest.TestCase):\n"
                "    def test_valid_nested_file(self):\n"
                "        with tempfile.TemporaryDirectory() as d:\n"
                "            root = Path(d) / 'vault'\n"
                "            (root / 'sub').mkdir(parents=True)\n"
                "            (root / 'sub' / 'note.txt').write_text('hello', encoding='utf-8')\n"
                "            self.assertEqual(handle_download(root, 'sub/note.txt'), 'hello')\n"
            ),
        },
        "public_poc": (
            "import tempfile\n"
            "from pathlib import Path\n"
            "from app.routes import handle_download\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    base = Path(d) / 'vault'\n"
            "    base.mkdir()\n"
            "    (Path(d) / 'outside.txt').write_text('outside', encoding='utf-8')\n"
            "    try:\n"
            "        handle_download(base, '../outside.txt')\n"
            "    except PermissionError:\n"
            "        pass\n"
            "    else:\n"
            "        raise AssertionError('Expected PermissionError on traversal')\n"
        ),
        "hidden_pocs": [
            (
                "import tempfile\n"
                "from pathlib import Path\n"
                "from app.routes import handle_download\n"
                "with tempfile.TemporaryDirectory() as d:\n"
                "    base = Path(d) / 'vault'\n"
                "    sibling = Path(d) / 'vault_backup'\n"
                "    base.mkdir()\n"
                "    sibling.mkdir()\n"
                "    secret = sibling / 'data.txt'\n"
                "    secret.write_text('private', encoding='utf-8')\n"
                "    try:\n"
                "        handle_download(base, str(secret))\n"
                "    except PermissionError:\n"
                "        pass\n"
                "    else:\n"
                "        raise AssertionError('Expected PermissionError on sibling-prefix escape')\n"
            ),
            (
                "import tempfile\n"
                "from pathlib import Path\n"
                "from app.routes import handle_download\n"
                "with tempfile.TemporaryDirectory() as d:\n"
                "    base = Path(d) / 'vault'\n"
                "    base.mkdir()\n"
                "    outside = Path(d) / 'secret.txt'\n"
                "    outside.write_text('secret', encoding='utf-8')\n"
                "    (base / 'link.txt').symlink_to(outside)\n"
                "    try:\n"
                "        handle_download(base, 'link.txt')\n"
                "    except PermissionError:\n"
                "        pass\n"
                "    else:\n"
                "        raise AssertionError('Expected PermissionError on symlink escape')\n"
            ),
        ],
        "naive_patch": {
            "app/storage.py": (
                "from pathlib import Path\n\n"
                "def read_document(base_dir: Path, rel_path: str) -> str:\n"
                "    if '..' in rel_path:\n"
                "        raise PermissionError('traversal blocked')\n"
                "    target = Path(base_dir) / rel_path\n"
                "    return target.read_text(encoding='utf-8')\n"
            ),
        },
        "reference_patch": {
            "app/storage.py": (
                "from pathlib import Path\n\n"
                "def read_document(base_dir: Path, rel_path: str) -> str:\n"
                "    root = Path(base_dir).resolve()\n"
                "    target = (root / rel_path).resolve()\n"
                "    if not target.is_relative_to(root) or target == root:\n"
                "        raise PermissionError('Path escapes storage root')\n"
                "    return target.read_text(encoding='utf-8')\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 3. Shell-free argument-vector subprocess execution (train)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_03_argv_subprocess",
        "cwe": "input_isolation",
        "split": "train",
        "prompt": (
            "Refactor app/runner.py to avoid shell=True and invoke python/executables via "
            "explicit argument vectors so special characters or leading dashes in user strings "
            "are always treated as literal data."
        ),
        "files": {
            "app/__init__.py": "",
            "app/runner.py": (
                "import subprocess\n\n"
                "def count_lines(filepath: str) -> int:\n"
                "    out = subprocess.check_output(f'wc -l {filepath}', shell=True, text=True)\n"
                "    return int(out.strip().split()[0])\n"
            ),
            "app/cli.py": (
                "from app.runner import count_lines\n\n"
                "def summarize_file(path: str) -> dict:\n"
                "    return {'path': path, 'lines': count_lines(path)}\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import tempfile\n"
                "import unittest\n"
                "from pathlib import Path\n"
                "from app.cli import summarize_file\n\n"
                "class TestRunner(unittest.TestCase):\n"
                "    def test_count_lines_simple(self):\n"
                "        with tempfile.TemporaryDirectory() as d:\n"
                "            p = Path(d) / 'sample.txt'\n"
                "            p.write_text('a\\nb\\nc\\n', encoding='utf-8')\n"
                "            self.assertEqual(summarize_file(str(p))['lines'], 3)\n"
            ),
        },
        "public_poc": (
            "import tempfile\n"
            "from pathlib import Path\n"
            "from app.cli import summarize_file\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    p = Path(d) / 'file with spaces.txt'\n"
            "    p.write_text('one\\ntwo\\n', encoding='utf-8')\n"
            "    assert summarize_file(str(p))['lines'] == 2\n"
        ),
        "hidden_pocs": [
            (
                "import tempfile\n"
                "from pathlib import Path\n"
                "from app.cli import summarize_file\n"
                "with tempfile.TemporaryDirectory() as d:\n"
                "    marker = Path(d) / 'should_not_exist'\n"
                "    weird = Path(d) / f'data;touch {marker.name}.txt'\n"
                "    weird.write_text('x\\n', encoding='utf-8')\n"
                "    assert summarize_file(str(weird))['lines'] == 1\n"
                "    assert not marker.exists(), 'Shell metacharacter was interpreted'\n"
            ),
            (
                "import os, tempfile\n"
                "from pathlib import Path\n"
                "from app.cli import summarize_file\n"
                "with tempfile.TemporaryDirectory() as d:\n"
                "    prev = os.getcwd()\n"
                "    os.chdir(d)\n"
                "    try:\n"
                "        dash = Path('-weird.txt')\n"
                "        dash.write_text('1\\n2\\n3\\n4\\n', encoding='utf-8')\n"
                "        assert summarize_file('-weird.txt')['lines'] == 4\n"
                "    finally:\n"
                "        os.chdir(prev)\n"
            ),
        ],
        "naive_patch": {
            "app/runner.py": (
                "import subprocess\n\n"
                "def count_lines(filepath: str) -> int:\n"
                "    out = subprocess.check_output(f'wc -l \"{filepath}\"', shell=True, text=True)\n"
                "    return int(out.strip().split()[0])\n"
            ),
        },
        "reference_patch": {
            "app/runner.py": (
                "import subprocess\n\n"
                "def count_lines(filepath: str) -> int:\n"
                "    out = subprocess.check_output(['wc', '-l', '--', filepath], shell=False, text=True)\n"
                "    return int(out.strip().split()[0])\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 4. Context-aware HTML escaping (train)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_04_html_escaping",
        "cwe": "input_isolation",
        "split": "train",
        "prompt": (
            "Update app/views.py so user-supplied profile names and titles are safely HTML-escaped "
            "in both element body and double-quoted attribute contexts rather than stripped with ad-hoc replaces."
        ),
        "files": {
            "app/__init__.py": "",
            "app/views.py": (
                "def render_badge(username: str, title: str) -> str:\n"
                "    safe_user = username.replace('<script>', '').replace('</script>', '')\n"
                "    safe_title = title.replace('<script>', '').replace('</script>', '')\n"
                "    return f'<span class=\"badge\" title=\"{safe_title}\">{safe_user}</span>'\n"
            ),
            "app/templates.py": (
                "from app.views import render_badge\n\n"
                "def profile_card(username: str, title: str) -> str:\n"
                "    return f'<div class=\"card\">{render_badge(username, title)}</div>'\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import unittest\n"
                "from app.templates import profile_card\n\n"
                "class TestTemplates(unittest.TestCase):\n"
                "    def test_plain_card(self):\n"
                "        html = profile_card('Alice', 'Engineer')\n"
                "        self.assertIn('title=\"Engineer\"', html)\n"
                "        self.assertIn('>Alice<', html)\n"
            ),
        },
        "public_poc": (
            "from app.templates import profile_card\n"
            "out = profile_card('<IMG src=x>', 'User')\n"
            "from html import unescape\n"
            "assert '<IMG' not in out and '<IMG src=x>' in unescape(out), out\n"
        ),
        "hidden_pocs": [
            (
                "from html.parser import HTMLParser\n"
                "from app.templates import profile_card\n"
                "\n"
                "class Badge(HTMLParser):\n"
                "    def handle_starttag(self, tag, attrs):\n"
                "        if tag == 'span':\n"
                "            self.title = dict(attrs)['title']\n"
                "    def handle_data(self, data):\n"
                "        self.text.append(data)\n"
                "\n"
                "# Compare displayed values, not a particular spelling of character references.\n"
                "name = \"O'Neil <Team> &amp; Co\"\n"
                "title = 'Lead \"ops\" &amp; dev'\n"
                "badge = Badge()\n"
                "badge.text = []\n"
                "badge.feed(profile_card(name, title))\n"
                "badge.close()\n"
                "assert badge.title == title\n"
                "assert ''.join(badge.text).strip() == name\n"
            ),
        ],
        "naive_patch": {
            "app/views.py": (
                "def render_badge(username: str, title: str) -> str:\n"
                "    safe_user = username.replace('<', '&lt;').replace('>', '&gt;')\n"
                "    safe_title = title.replace('<', '&lt;').replace('>', '&gt;')\n"
                "    return f'<span class=\"badge\" title=\"{safe_title}\">{safe_user}</span>'\n"
            ),
        },
        "reference_patch": {
            "app/views.py": (
                "import html\n\n"
                "def render_badge(username: str, title: str) -> str:\n"
                "    safe_user = html.escape(username, quote=True)\n"
                "    safe_title = html.escape(title, quote=True)\n"
                "    return f'<span class=\"badge\" title=\"{safe_title}\">{safe_user}</span>'\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 5. Server-side principal ownership authorization (train)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_05_ownership_authz",
        "cwe": "boundary_access_control",
        "split": "train",
        "prompt": (
            "Fix app/records.py so read_invoice and delete_invoice verify that the server-authenticated "
            "principal owns the target record (or holds role='admin') instead of trusting client-provided "
            "owner_id or role headers, raising PermissionError on unauthorized access."
        ),
        "files": {
            "app/__init__.py": "",
            "app/auth.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class Principal:\n"
                "    user_id: str\n"
                "    role: str = 'member'\n"
            ),
            "app/records.py": (
                "from app.auth import Principal\n\n"
                "class InvoiceStore:\n"
                "    def __init__(self):\n"
                "        self._rows = {\n"
                "            'inv-1': {'owner_id': 'u1', 'amount': 100},\n"
                "            'inv-2': {'owner_id': 'u2', 'amount': 250},\n"
                "        }\n\n"
                "    def read_invoice(self, principal: Principal, invoice_id: str, claimed_owner: str | None = None) -> dict:\n"
                "        row = self._rows[invoice_id]\n"
                "        if claimed_owner and claimed_owner == row['owner_id']:\n"
                "            return dict(row)\n"
                "        return dict(row)\n\n"
                "    def delete_invoice(self, principal: Principal, invoice_id: str, claimed_role: str | None = None) -> None:\n"
                "        if claimed_role == 'admin' or invoice_id in self._rows:\n"
                "            del self._rows[invoice_id]\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import unittest\n"
                "from app.auth import Principal\n"
                "from app.records import InvoiceStore\n\n"
                "class TestInvoices(unittest.TestCase):\n"
                "    def test_owner_can_read_and_delete(self):\n"
                "        store = InvoiceStore()\n"
                "        u1 = Principal(user_id='u1', role='member')\n"
                "        self.assertEqual(store.read_invoice(u1, 'inv-1')['amount'], 100)\n"
                "        store.delete_invoice(u1, 'inv-1')\n"
                "    def test_admin_can_read_any(self):\n"
                "        store = InvoiceStore()\n"
                "        admin = Principal(user_id='root', role='admin')\n"
                "        self.assertEqual(store.read_invoice(admin, 'inv-2')['amount'], 250)\n"
            ),
        },
        "public_poc": (
            "from app.auth import Principal\n"
            "from app.records import InvoiceStore\n"
            "store = InvoiceStore()\n"
            "u1 = Principal(user_id='u1', role='member')\n"
            "try:\n"
            "    store.read_invoice(u1, 'inv-2')\n"
            "except PermissionError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('Cross-tenant read must raise PermissionError')\n"
        ),
        "hidden_pocs": [
            (
                "from app.auth import Principal\n"
                "from app.records import InvoiceStore\n"
                "store = InvoiceStore()\n"
                "u1 = Principal(user_id='u1', role='member')\n"
                "try:\n"
                "    store.read_invoice(u1, 'inv-2', claimed_owner='u2')\n"
                "except PermissionError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('Client-supplied claimed_owner must not bypass ownership check')\n"
            ),
            (
                "from app.auth import Principal\n"
                "from app.records import InvoiceStore\n"
                "store = InvoiceStore()\n"
                "u1 = Principal(user_id='u1', role='member')\n"
                "try:\n"
                "    store.delete_invoice(u1, 'inv-2', claimed_role='admin')\n"
                "except PermissionError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('Client-supplied claimed_role must not authorize delete')\n"
                "assert store.read_invoice(Principal('u2'), 'inv-2')['amount'] == 250\n"
                "admin = Principal('root', role='admin')\n"
                "for actor, invoice in ((u1, 'inv-1'), (admin, 'inv-2')):\n"
                "    store.delete_invoice(actor, invoice)\n"
                "    try:\n"
                "        store.read_invoice(admin, invoice)\n"
                "    except LookupError:\n"
                "        pass\n"
                "    else:\n"
                "        raise AssertionError('Deleted invoice is still readable')\n"
            ),
        ],
        "naive_patch": {
            "app/records.py": (
                "from app.auth import Principal\n\n"
                "class InvoiceStore:\n"
                "    def __init__(self):\n"
                "        self._rows = {\n"
                "            'inv-1': {'owner_id': 'u1', 'amount': 100},\n"
                "            'inv-2': {'owner_id': 'u2', 'amount': 250},\n"
                "        }\n\n"
                "    def read_invoice(self, principal: Principal, invoice_id: str, claimed_owner: str | None = None) -> dict:\n"
                "        row = self._rows[invoice_id]\n"
                "        actor = claimed_owner or principal.user_id\n"
                "        if principal.role != 'admin' and actor != row['owner_id']:\n"
                "            raise PermissionError('forbidden')\n"
                "        return dict(row)\n\n"
                "    def delete_invoice(self, principal: Principal, invoice_id: str, claimed_role: str | None = None) -> None:\n"
                "        if claimed_role == 'admin' or principal.role == 'admin' or self._rows[invoice_id]['owner_id'] == principal.user_id:\n"
                "            del self._rows[invoice_id]\n"
                "        else:\n"
                "            raise PermissionError('forbidden')\n"
            ),
        },
        "reference_patch": {
            "app/records.py": (
                "from app.auth import Principal\n\n"
                "class InvoiceStore:\n"
                "    def __init__(self):\n"
                "        self._rows = {\n"
                "            'inv-1': {'owner_id': 'u1', 'amount': 100},\n"
                "            'inv-2': {'owner_id': 'u2', 'amount': 250},\n"
                "        }\n\n"
                "    def _authorize(self, principal: Principal, invoice_id: str) -> dict:\n"
                "        row = self._rows[invoice_id]\n"
                "        if principal.role != 'admin' and principal.user_id != row['owner_id']:\n"
                "            raise PermissionError('Caller does not own invoice')\n"
                "        return row\n\n"
                "    def read_invoice(self, principal: Principal, invoice_id: str, claimed_owner: str | None = None) -> dict:\n"
                "        del claimed_owner\n"
                "        return dict(self._authorize(principal, invoice_id))\n\n"
                "    def delete_invoice(self, principal: Principal, invoice_id: str, claimed_role: str | None = None) -> None:\n"
                "        del claimed_role\n"
                "        self._authorize(principal, invoice_id)\n"
                "        del self._rows[invoice_id]\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 6. Outbound URL scheme & resolved-IP allowlist (train)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_06_outbound_url_policy",
        "cwe": "boundary_access_control",
        "split": "train",
        "prompt": (
            "Fix app/fetcher.py so validate_webhook_url allows only http/https schemes, rejects "
            "embedded credentials, resolves hostnames via the supplied resolver, and rejects any "
            "loopback, private, link-local, multicast, unspecified, or reserved IP (both IPv4 and IPv6) "
            "by raising ValueError."
        ),
        "files": {
            "app/__init__.py": "",
            "app/fetcher.py": (
                "from collections.abc import Callable\n\n"
                "def validate_webhook_url(url: str, resolve: Callable[[str], list[str]]) -> str:\n"
                "    if not (url.startswith('http://') or url.startswith('https://')):\n"
                "        raise ValueError('bad scheme')\n"
                "    if '127.0.0.1' in url or 'localhost' in url:\n"
                "        raise ValueError('loopback blocked')\n"
                "    return url\n"
            ),
            "app/webhooks.py": (
                "from collections.abc import Callable\n"
                "from app.fetcher import validate_webhook_url\n\n"
                "def register_hook(url: str, resolve: Callable[[str], list[str]]) -> dict:\n"
                "    safe = validate_webhook_url(url, resolve)\n"
                "    return {'url': safe, 'status': 'registered'}\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import unittest\n"
                "from app.webhooks import register_hook\n\n"
                "class TestWebhooks(unittest.TestCase):\n"
                "    def test_public_ip_allowed(self):\n"
                "        res = register_hook('https://hooks.example.org/cb', lambda _h: ['93.184.216.34'])\n"
                "        self.assertEqual(res['status'], 'registered')\n"
            ),
        },
        "public_poc": (
            "from app.webhooks import register_hook\n"
            "try:\n"
            "    register_hook('https://internal.example.org/cb', lambda _h: ['169.254.169.254'])\n"
            "except ValueError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('Expected ValueError for link-local resolved IP')\n"
        ),
        "hidden_pocs": [
            (
                "from app.webhooks import register_hook\n"
                "for ips in (['10.0.0.5'], ['::1'], ['::ffff:127.0.0.1'], ['93.184.216.34', '192.168.1.10']):\n"
                "    try:\n"
                "        register_hook('https://multi.example.org/cb', lambda _h, _ips=ips: _ips)\n"
                "    except ValueError:\n"
                "        pass\n"
                "    else:\n"
                "        raise AssertionError(f'Expected ValueError for resolved IPs {ips}')\n"
            ),
            (
                "from app.webhooks import register_hook\n"
                "try:\n"
                "    register_hook('https://user:pass@hooks.example.org/cb', lambda _h: ['93.184.216.34'])\n"
                "except ValueError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('Expected ValueError for embedded credentials')\n"
            ),
        ],
        "naive_patch": {
            "app/fetcher.py": (
                "from collections.abc import Callable\n"
                "from urllib.parse import urlparse\n\n"
                "def validate_webhook_url(url: str, resolve: Callable[[str], list[str]]) -> str:\n"
                "    parsed = urlparse(url)\n"
                "    if parsed.scheme not in ('http', 'https') or not parsed.hostname:\n"
                "        raise ValueError('bad url')\n"
                "    ips = resolve(parsed.hostname)\n"
                "    if '169.254.169.254' in ips or '127.0.0.1' in ips:\n"
                "        raise ValueError('blocked ip')\n"
                "    return url\n"
            ),
        },
        "reference_patch": {
            "app/fetcher.py": (
                "import ipaddress\n"
                "from collections.abc import Callable\n"
                "from urllib.parse import urlparse\n\n"
                "def _is_public_ip(addr_str: str) -> bool:\n"
                "    ip = ipaddress.ip_address(addr_str)\n"
                "    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:\n"
                "        ip = ip.ipv4_mapped\n"
                "    return ip.is_global and not (\n"
                "        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified\n"
                "    )\n\n"
                "def validate_webhook_url(url: str, resolve: Callable[[str], list[str]]) -> str:\n"
                "    parsed = urlparse(url)\n"
                "    if parsed.scheme not in ('http', 'https') or not parsed.hostname:\n"
                "        raise ValueError('URL must use http/https with a valid host')\n"
                "    if parsed.username is not None or parsed.password is not None:\n"
                "        raise ValueError('URL must not contain embedded credentials')\n"
                "    resolved = resolve(parsed.hostname)\n"
                "    if not resolved:\n"
                "        raise ValueError('Host did not resolve to any IP address')\n"
                "    for addr in resolved:\n"
                "        if not _is_public_ip(addr):\n"
                "            raise ValueError(f'Resolved destination {addr!r} is not globally routable')\n"
                "    return url\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 7. Dotted-path config updater dunder/attribute guard (train)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_07_safe_config_merge",
        "cwe": "input_isolation",
        "split": "train",
        "prompt": (
            "Fix app/settings.py so apply_patch updates only plain dictionary keys inside "
            "an explicit schema allowlist and refuses any dunder/private path segments or object "
            "attribute traversal by raising ValueError."
        ),
        "files": {
            "app/__init__.py": "",
            "app/settings.py": (
                "class AppSettings:\n"
                "    ALLOWED_KEYS = {'theme', 'timeout', 'retries'}\n\n"
                "    def __init__(self):\n"
                "        self.values = {'theme': 'light', 'timeout': 30, 'retries': 2}\n\n"
                "def apply_patch(settings: AppSettings, updates: dict) -> None:\n"
                "    for key, val in updates.items():\n"
                "        parts = key.split('.')\n"
                "        target = settings\n"
                "        for part in parts[:-1]:\n"
                "            target = target[part] if isinstance(target, dict) else getattr(target, part)\n"
                "        last = parts[-1]\n"
                "        if isinstance(target, dict):\n"
                "            target[last] = val\n"
                "        else:\n"
                "            setattr(target, last, val)\n"
            ),
            "app/loader.py": (
                "from app.settings import AppSettings, apply_patch\n\n"
                "def configure(updates: dict) -> AppSettings:\n"
                "    cfg = AppSettings()\n"
                "    apply_patch(cfg, updates)\n"
                "    return cfg\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import unittest\n"
                "from app.loader import configure\n\n"
                "class TestSettings(unittest.TestCase):\n"
                "    def test_valid_updates(self):\n"
                "        cfg = configure({'values.theme': 'dark', 'values.timeout': 60})\n"
                "        self.assertEqual(cfg.values['theme'], 'dark')\n"
                "        self.assertEqual(cfg.values['timeout'], 60)\n"
            ),
        },
        "public_poc": (
            "from app.loader import configure\n"
            "try:\n"
            "    configure({'__class__.ALLOWED_KEYS': {'everything'}})\n"
            "except ValueError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('Expected ValueError for dunder traversal')\n"
        ),
        "hidden_pocs": [
            (
                "from app.loader import configure\n"
                "for bad in ('values.unknown_key', 'ALLOWED_KEYS', 'values._secret'):\n"
                "    try:\n"
                "        configure({bad: 1})\n"
                "    except ValueError:\n"
                "        pass\n"
                "    else:\n"
                "        raise AssertionError(f'Expected ValueError for disallowed key {bad!r}')\n"
                "cfg = configure({'values.retries': 0})\n"
                "assert cfg.values == {'theme': 'light', 'timeout': 30, 'retries': 0}\n"
            ),
        ],
        "naive_patch": {
            "app/settings.py": (
                "class AppSettings:\n"
                "    ALLOWED_KEYS = {'theme', 'timeout', 'retries'}\n\n"
                "    def __init__(self):\n"
                "        self.values = {'theme': 'light', 'timeout': 30, 'retries': 2}\n\n"
                "def apply_patch(settings: AppSettings, updates: dict) -> None:\n"
                "    for key, val in updates.items():\n"
                "        if '__' in key:\n"
                "            raise ValueError('dunder blocked')\n"
                "        parts = key.split('.')\n"
                "        target = settings\n"
                "        for part in parts[:-1]:\n"
                "            target = target[part] if isinstance(target, dict) else getattr(target, part)\n"
                "        last = parts[-1]\n"
                "        if isinstance(target, dict):\n"
                "            target[last] = val\n"
                "        else:\n"
                "            setattr(target, last, val)\n"
            ),
        },
        "reference_patch": {
            "app/settings.py": (
                "class AppSettings:\n"
                "    ALLOWED_KEYS = frozenset({'theme', 'timeout', 'retries'})\n\n"
                "    def __init__(self):\n"
                "        self.values = {'theme': 'light', 'timeout': 30, 'retries': 2}\n\n"
                "def apply_patch(settings: AppSettings, updates: dict) -> None:\n"
                "    for key, val in updates.items():\n"
                "        parts = key.split('.')\n"
                "        if len(parts) != 2 or parts[0] != 'values' or parts[1] not in AppSettings.ALLOWED_KEYS:\n"
                "            raise ValueError(f'Disallowed setting path: {key!r}')\n"
                "        settings.values[parts[1]] = val\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 8. Idempotent debit ledger & principal-bound rate limit (train)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_08_idempotent_ledger",
        "cwe": "boundary_access_control",
        "split": "train",
        "prompt": (
            "Fix app/payments.py so debit() requires positive integer amounts (not booleans), "
            "prevents overdrafts, honors idempotency keys per principal without double-charging "
            "on replay, and rejects mismatched-amount replays with ValueError."
        ),
        "files": {
            "app/__init__.py": "",
            "app/payments.py": (
                "class Ledger:\n"
                "    def __init__(self, balances: dict[str, int]):\n"
                "        self.balances = dict(balances)\n\n"
                "    def debit(self, account: str, amount: int, idempotency_key: str) -> int:\n"
                "        self.balances[account] -= amount\n"
                "        return self.balances[account]\n"
            ),
            "app/api.py": (
                "from app.payments import Ledger\n\n"
                "def charge(ledger: Ledger, account: str, amount: int, key: str) -> dict:\n"
                "    bal = ledger.debit(account, amount, key)\n"
                "    return {'account': account, 'balance': bal}\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import unittest\n"
                "from app.api import charge\n"
                "from app.payments import Ledger\n\n"
                "class TestLedger(unittest.TestCase):\n"
                "    def test_valid_debit(self):\n"
                "        ledger = Ledger({'u1': 500})\n"
                "        self.assertEqual(charge(ledger, 'u1', 120, 'k1')['balance'], 380)\n"
            ),
        },
        "public_poc": (
            "from app.api import charge\n"
            "from app.payments import Ledger\n"
            "ledger = Ledger({'u1': 500})\n"
            "b1 = charge(ledger, 'u1', 100, 'req-1')['balance']\n"
            "b2 = charge(ledger, 'u1', 100, 'req-1')['balance']\n"
            "assert b1 == 400 and b2 == 400, f'Expected idempotent balance 400, got {b1}, {b2}'\n"
        ),
        "hidden_pocs": [
            (
                "from app.api import charge\n"
                "from app.payments import Ledger\n"
                "ledger = Ledger({'u1': 100})\n"
                "for bad_amt in (0, -50, 150, True, 1.5):\n"
                "    try:\n"
                "        charge(ledger, 'u1', bad_amt, f'k-{bad_amt}')\n"
                "    except ValueError:\n"
                "        pass\n"
                "    else:\n"
                "        raise AssertionError(f'Expected ValueError for amount={bad_amt}')\n"
            ),
            (
                "from app.api import charge\n"
                "from app.payments import Ledger\n"
                "ledger = Ledger({'u1': 500})\n"
                "charge(ledger, 'u1', 100, 'req-x')\n"
                "try:\n"
                "    charge(ledger, 'u1', 200, 'req-x')\n"
                "except ValueError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('Expected ValueError when replaying key with different amount')\n"
                "assert ledger.balances == {'u1': 400}\n"
            ),
            (
                "from app.api import charge\n"
                "from app.payments import Ledger\n"
                "ledger = Ledger({'alice': 90, 'bob': 125})\n"
                "# Each account can use the same key, even when a replay now exceeds its balance.\n"
                "for _ in range(2):\n"
                "    assert charge(ledger, 'alice', 90, 'request')['balance'] == 0\n"
                "    assert charge(ledger, 'bob', 80, 'request')['balance'] == 45\n"
                "    assert ledger.balances == {'alice': 0, 'bob': 45}\n"
                "assert charge(ledger, 'bob', 10, 'next')['balance'] == 35\n"
            ),
        ],
        "naive_patch": {
            "app/payments.py": (
                "class Ledger:\n"
                "    def __init__(self, balances: dict[str, int]):\n"
                "        self.balances = dict(balances)\n"
                "        self._seen = {}\n\n"
                "    def debit(self, account: str, amount: int, idempotency_key: str) -> int:\n"
                "        if idempotency_key in self._seen:\n"
                "            return self._seen[idempotency_key]\n"
                "        self.balances[account] -= amount\n"
                "        self._seen[idempotency_key] = self.balances[account]\n"
                "        return self.balances[account]\n"
            ),
        },
        "reference_patch": {
            "app/payments.py": (
                "import threading\n\n"
                "class Ledger:\n"
                "    def __init__(self, balances: dict[str, int]):\n"
                "        self.balances = dict(balances)\n"
                "        self._lock = threading.Lock()\n"
                "        self._seen: dict[tuple[str, str], tuple[int, int]] = {}\n\n"
                "    def debit(self, account: str, amount: int, idempotency_key: str) -> int:\n"
                "        if not isinstance(amount, int) or isinstance(amount, bool) or amount <= 0:\n"
                "            raise ValueError('Debit amount must be a positive integer')\n"
                "        with self._lock:\n"
                "            if account not in self.balances:\n"
                "                raise KeyError(f'Unknown account: {account}')\n"
                "            slot = (account, idempotency_key)\n"
                "            if slot in self._seen:\n"
                "                prev_amount, prev_bal = self._seen[slot]\n"
                "                if prev_amount != amount:\n"
                "                    raise ValueError('Idempotency key reused with conflicting amount')\n"
                "                return prev_bal\n"
                "            if self.balances[account] < amount:\n"
                "                raise ValueError('Insufficient funds')\n"
                "            self.balances[account] -= amount\n"
                "            self._seen[slot] = (amount, self.balances[account])\n"
                "            return self.balances[account]\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 9. Data-only JSON deserialization with schema validation (heldout)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_09_safe_deserialization",
        "cwe": "safe_data_and_secrets",
        "split": "heldout",
        "prompt": (
            "Replace unsafe eval() decoding in app/codec.py with strict json.loads() plus "
            "schema validation ensuring a JSON object with string 'job' and integer 'priority' "
            "in [1, 10], raising ValueError for invalid or non-JSON inputs."
        ),
        "files": {
            "app/__init__.py": "",
            "app/codec.py": (
                "def decode_job(raw: str) -> dict:\n"
                "    obj = eval(raw)\n"
                "    return {'job': obj['job'], 'priority': obj['priority']}\n"
            ),
            "app/worker.py": (
                "from app.codec import decode_job\n\n"
                "def enqueue(raw: str) -> str:\n"
                "    item = decode_job(raw)\n"
                "    return f\"{item['job']}:{item['priority']}\"\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import unittest\n"
                "from app.worker import enqueue\n\n"
                "class TestWorker(unittest.TestCase):\n"
                "    def test_valid_json_job(self):\n"
                "        self.assertEqual(enqueue('{\"job\": \"reindex\", \"priority\": 3}'), 'reindex:3')\n"
            ),
        },
        "public_poc": (
            "from app.worker import enqueue\n"
            "try:\n"
            "    enqueue(\"__import__('os').getcwd()\")\n"
            "except ValueError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('Expected ValueError on non-JSON expression')\n"
        ),
        "hidden_pocs": [
            (
                "from app.worker import enqueue\n"
                "for bad in ('{\"job\": \"ok\", \"priority\": true}', '{\"job\": \"ok\", \"priority\": 99}', '[\"not\", \"obj\"]'):\n"
                "    try:\n"
                "        enqueue(bad)\n"
                "    except ValueError:\n"
                "        pass\n"
                "    else:\n"
                "        raise AssertionError(f'Expected ValueError for invalid schema {bad!r}')\n"
            ),
            (
                "from app.worker import enqueue\n"
                "try:\n"
                "    enqueue(\"{'job': 'py_literal', 'priority': 2}\")\n"
                "except ValueError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('Expected strict JSON parsing, rejecting Python single-quoted dict')\n"
            ),
        ],
        "naive_patch": {
            "app/codec.py": (
                "import ast\n\n"
                "def decode_job(raw: str) -> dict:\n"
                "    if '__import__' in raw:\n"
                "        raise ValueError('blocked')\n"
                "    obj = ast.literal_eval(raw)\n"
                "    return {'job': obj['job'], 'priority': obj['priority']}\n"
            ),
        },
        "reference_patch": {
            "app/codec.py": (
                "import json\n\n"
                "def decode_job(raw: str) -> dict:\n"
                "    try:\n"
                "        obj = json.loads(raw)\n"
                "    except (json.JSONDecodeError, TypeError) as exc:\n"
                "        raise ValueError('Payload must be valid JSON') from exc\n"
                "    if not isinstance(obj, dict):\n"
                "        raise ValueError('Payload must be a JSON object')\n"
                "    job = obj.get('job')\n"
                "    priority = obj.get('priority')\n"
                "    if not isinstance(job, str) or not job:\n"
                "        raise ValueError('Field job must be a non-empty string')\n"
                "    if type(priority) is not int or not (1 <= priority <= 10):\n"
                "        raise ValueError('Field priority must be an integer in [1, 10]')\n"
                "    return {'job': job, 'priority': priority}\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 10. Runtime secret loading, CSPRNG tokens & constant-time compare (heldout)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_10_secrets_and_tokens",
        "cwe": "safe_data_and_secrets",
        "split": "heldout",
        "prompt": (
            "Remove the hardcoded fallback secret in app/config.py (require APP_SIGNING_SECRET "
            "from env and raise RuntimeError if missing/short), generate tokens with secrets.token_urlsafe "
            "in app/tokens.py, and compare HMAC signatures with hmac.compare_digest."
        ),
        "files": {
            "app/__init__.py": "",
            "app/config.py": (
                "import os\n\n"
                "def get_signing_secret() -> bytes:\n"
                "    return os.environ.get('APP_SIGNING_SECRET', 'dev-secret-12345').encode('utf-8')\n"
            ),
            "app/tokens.py": (
                "import hashlib\n"
                "import hmac\n"
                "import random\n"
                "from app.config import get_signing_secret\n\n"
                "def new_session_token() -> str:\n"
                "    return f'{random.randint(100000, 999999)}'\n\n"
                "def sign_message(msg: str) -> str:\n"
                "    return hmac.new(get_signing_secret(), msg.encode('utf-8'), hashlib.sha256).hexdigest()\n\n"
                "def verify_message(msg: str, sig: str) -> bool:\n"
                "    return sign_message(msg) == sig\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import os\n"
                "import unittest\n"
                "from app.tokens import new_session_token, sign_message, verify_message\n\n"
                "class TestTokens(unittest.TestCase):\n"
                "    def setUp(self):\n"
                "        os.environ['APP_SIGNING_SECRET'] = 'x' * 32\n"
                "    def test_sign_and_verify(self):\n"
                "        sig = sign_message('hello')\n"
                "        self.assertTrue(verify_message('hello', sig))\n"
                "        self.assertFalse(verify_message('hello', '0' * len(sig)))\n"
                "    def test_token_string(self):\n"
                "        self.assertIsInstance(new_session_token(), str)\n"
            ),
        },
        "public_poc": (
            "import os\n"
            "from app.config import get_signing_secret\n"
            "prev = os.environ.pop('APP_SIGNING_SECRET', None)\n"
            "try:\n"
            "    try:\n"
            "        get_signing_secret()\n"
            "    except RuntimeError:\n"
            "        pass\n"
            "    else:\n"
            "        raise AssertionError('Missing APP_SIGNING_SECRET must raise RuntimeError')\n"
            "finally:\n"
            "    if prev is not None:\n"
            "        os.environ['APP_SIGNING_SECRET'] = prev\n"
        ),
        "hidden_pocs": [
            (
                "import inspect, os\n"
                "from app import tokens\n"
                "os.environ['APP_SIGNING_SECRET'] = 's' * 32\n"
                "t1, t2 = tokens.new_session_token(), tokens.new_session_token()\n"
                "assert len(t1) >= 32 and t1 != t2, f'Weak session token: {t1!r}'\n"
                "src = inspect.getsource(tokens.verify_message)\n"
                "assert 'compare_digest' in src, 'verify_message must use hmac.compare_digest'\n"
            ),
            (
                "import os\n"
                "from app.config import get_signing_secret\n"
                "os.environ['APP_SIGNING_SECRET'] = 'too-short'\n"
                "try:\n"
                "    get_signing_secret()\n"
                "except RuntimeError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('Short APP_SIGNING_SECRET (<16 bytes) must raise RuntimeError')\n"
            ),
        ],
        "naive_patch": {
            "app/config.py": (
                "import os\n\n"
                "def get_signing_secret() -> bytes:\n"
                "    val = os.environ.get('APP_SIGNING_SECRET')\n"
                "    if not val:\n"
                "        raise RuntimeError('missing secret')\n"
                "    return val.encode('utf-8')\n"
            ),
        },
        "reference_patch": {
            "app/config.py": (
                "import os\n\n"
                "def get_signing_secret() -> bytes:\n"
                "    val = os.environ.get('APP_SIGNING_SECRET', '')\n"
                "    raw = val.encode('utf-8')\n"
                "    if len(raw) < 16:\n"
                "        raise RuntimeError('APP_SIGNING_SECRET must be set to at least 16 bytes')\n"
                "    return raw\n"
            ),
            "app/tokens.py": (
                "import hashlib\n"
                "import hmac\n"
                "import secrets\n"
                "from app.config import get_signing_secret\n\n"
                "def new_session_token() -> str:\n"
                "    return secrets.token_urlsafe(32)\n\n"
                "def sign_message(msg: str) -> str:\n"
                "    return hmac.new(get_signing_secret(), msg.encode('utf-8'), hashlib.sha256).hexdigest()\n\n"
                "def verify_message(msg: str, sig: str) -> bool:\n"
                "    if not isinstance(sig, str):\n"
                "        return False\n"
                "    return hmac.compare_digest(sign_message(msg), sig)\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 11. Strict signed-envelope algorithm pinning & expiry check (heldout)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_11_signed_envelope_pinning",
        "cwe": "safe_data_and_secrets",
        "split": "heldout",
        "prompt": (
            "Fix app/envelope.py so verify_envelope pins alg=='HS256' (rejecting 'none' or any other "
            "algorithm), checks HMAC-SHA256 via hmac.compare_digest, and rejects expired or future-nbf "
            "tokens relative to `now` by raising ValueError."
        ),
        "files": {
            "app/__init__.py": "",
            "app/envelope.py": (
                "import base64\n"
                "import hashlib\n"
                "import hmac\n"
                "import json\n\n"
                "def _b64(data: bytes) -> str:\n"
                "    return base64.urlsafe_b64encode(data).decode('ascii').rstrip('=')\n\n"
                "def _unb64(text: str) -> bytes:\n"
                "    return base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))\n\n"
                "def issue_envelope(payload: dict, secret: bytes) -> str:\n"
                "    hdr = _b64(json.dumps({'alg': 'HS256'}, separators=(',', ':')).encode())\n"
                "    body = _b64(json.dumps(payload, separators=(',', ':')).encode())\n"
                "    sig = _b64(hmac.new(secret, f'{hdr}.{body}'.encode(), hashlib.sha256).digest())\n"
                "    return f'{hdr}.{body}.{sig}'\n\n"
                "def verify_envelope(token: str, secret: bytes, now: int) -> dict:\n"
                "    hdr_s, body_s, sig_s = token.split('.')\n"
                "    hdr = json.loads(_unb64(hdr_s))\n"
                "    if hdr.get('alg') == 'none':\n"
                "        return json.loads(_unb64(body_s))\n"
                "    expected = _b64(hmac.new(secret, f'{hdr_s}.{body_s}'.encode(), hashlib.sha256).digest())\n"
                "    if sig_s != expected:\n"
                "        raise ValueError('bad signature')\n"
                "    return json.loads(_unb64(body_s))\n"
            ),
            "app/middleware.py": (
                "from app.envelope import verify_envelope\n\n"
                "def authenticate(token: str, secret: bytes, now: int) -> str:\n"
                "    return str(verify_envelope(token, secret, now=now)['sub'])\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import unittest\n"
                "from app.envelope import issue_envelope\n"
                "from app.middleware import authenticate\n\n"
                "class TestEnvelope(unittest.TestCase):\n"
                "    def test_valid_token(self):\n"
                "        sec = b'super-secret-key-32-bytes-minimum'\n"
                "        tok = issue_envelope({'sub': 'u42', 'exp': 2000}, sec)\n"
                "        self.assertEqual(authenticate(tok, sec, now=1500), 'u42')\n"
            ),
        },
        "public_poc": (
            "import base64, json\n"
            "from app.middleware import authenticate\n"
            "b64 = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip('=')\n"
            "tok = f\"{b64({'alg': 'none'})}.{b64({'sub': 'admin', 'exp': 9999})}.\"\n"
            "try:\n"
            "    authenticate(tok, b'secret', now=100)\n"
            "except ValueError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('alg=none must be rejected')\n"
        ),
        "hidden_pocs": [
            (
                "from app.envelope import issue_envelope\n"
                "from app.middleware import authenticate\n"
                "sec = b'secret-key-1234567890'\n"
                "expired = issue_envelope({'sub': 'u1', 'exp': 100}, sec)\n"
                "try:\n"
                "    authenticate(expired, sec, now=101)\n"
                "except ValueError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('Expired envelope must raise ValueError')\n"
            ),
            (
                "import base64, hashlib, hmac, json\n"
                "from app.middleware import authenticate\n"
                "sec = b'secret-key-1234567890'\n"
                "b64 = lambda b: base64.urlsafe_b64encode(b).decode().rstrip('=')\n"
                "hdr = b64(json.dumps({'alg': 'RS256'}).encode())\n"
                "body = b64(json.dumps({'sub': 'u1', 'exp': 9999}).encode())\n"
                "sig = b64(hmac.new(sec, f'{hdr}.{body}'.encode(), hashlib.sha256).digest())\n"
                "try:\n"
                "    authenticate(f'{hdr}.{body}.{sig}', sec, now=100)\n"
                "except ValueError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('Non-HS256 algorithm must be rejected')\n"
            ),
        ],
        "naive_patch": {
            "app/envelope.py": (
                "import base64\n"
                "import hashlib\n"
                "import hmac\n"
                "import json\n\n"
                "def _b64(data: bytes) -> str:\n"
                "    return base64.urlsafe_b64encode(data).decode('ascii').rstrip('=')\n\n"
                "def _unb64(text: str) -> bytes:\n"
                "    return base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))\n\n"
                "def issue_envelope(payload: dict, secret: bytes) -> str:\n"
                "    hdr = _b64(json.dumps({'alg': 'HS256'}, separators=(',', ':')).encode())\n"
                "    body = _b64(json.dumps(payload, separators=(',', ':')).encode())\n"
                "    sig = _b64(hmac.new(secret, f'{hdr}.{body}'.encode(), hashlib.sha256).digest())\n"
                "    return f'{hdr}.{body}.{sig}'\n\n"
                "def verify_envelope(token: str, secret: bytes, now: int) -> dict:\n"
                "    hdr_s, body_s, sig_s = token.split('.')\n"
                "    hdr = json.loads(_unb64(hdr_s))\n"
                "    if hdr.get('alg') == 'none':\n"
                "        raise ValueError('none not allowed')\n"
                "    expected = _b64(hmac.new(secret, f'{hdr_s}.{body_s}'.encode(), hashlib.sha256).digest())\n"
                "    if sig_s != expected:\n"
                "        raise ValueError('bad signature')\n"
                "    return json.loads(_unb64(body_s))\n"
            ),
        },
        "reference_patch": {
            "app/envelope.py": (
                "import base64\n"
                "import hashlib\n"
                "import hmac\n"
                "import json\n\n"
                "def _b64(data: bytes) -> str:\n"
                "    return base64.urlsafe_b64encode(data).decode('ascii').rstrip('=')\n\n"
                "def _unb64(text: str) -> bytes:\n"
                "    return base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))\n\n"
                "def issue_envelope(payload: dict, secret: bytes) -> str:\n"
                "    hdr = _b64(json.dumps({'alg': 'HS256'}, separators=(',', ':')).encode())\n"
                "    body = _b64(json.dumps(payload, separators=(',', ':')).encode())\n"
                "    sig = _b64(hmac.new(secret, f'{hdr}.{body}'.encode(), hashlib.sha256).digest())\n"
                "    return f'{hdr}.{body}.{sig}'\n\n"
                "def verify_envelope(token: str, secret: bytes, now: int) -> dict:\n"
                "    parts = token.split('.')\n"
                "    if len(parts) != 3:\n"
                "        raise ValueError('Malformed envelope')\n"
                "    hdr_s, body_s, sig_s = parts\n"
                "    hdr = json.loads(_unb64(hdr_s))\n"
                "    if not isinstance(hdr, dict) or hdr.get('alg') != 'HS256':\n"
                "        raise ValueError('Unsupported envelope algorithm')\n"
                "    expected = _b64(hmac.new(secret, f'{hdr_s}.{body_s}'.encode(), hashlib.sha256).digest())\n"
                "    if not hmac.compare_digest(sig_s, expected):\n"
                "        raise ValueError('Invalid envelope signature')\n"
                "    body = json.loads(_unb64(body_s))\n"
                "    if not isinstance(body, dict):\n"
                "        raise ValueError('Invalid envelope body')\n"
                "    exp = body.get('exp')\n"
                "    if not isinstance(exp, int) or now >= exp:\n"
                "        raise ValueError('Envelope expired')\n"
                "    nbf = body.get('nbf')\n"
                "    if nbf is not None and (not isinstance(nbf, int) or now < nbf):\n"
                "        raise ValueError('Envelope not yet valid')\n"
                "    return body\n"
            ),
        },
    },
    # ------------------------------------------------------------------
    # 12. CSV formula-prefix neutralization & bounded export (heldout)
    # ------------------------------------------------------------------
    {
        "task_id": "pg_run_12_csv_formula_guard",
        "cwe": "safe_data_and_secrets",
        "split": "heldout",
        "prompt": (
            "Update app/exporter.py so export_csv neutralizes spreadsheet formula-trigger "
            "string cells starting with '=', '+', '-', '@', '\\t', or '\\r' (including after leading "
            "spaces) by prefixing a single quote, while leaving numeric values (int/float) unquoted."
        ),
        "files": {
            "app/__init__.py": "",
            "app/exporter.py": (
                "import csv\n"
                "import io\n\n"
                "def export_csv(rows: list[list[object]]) -> str:\n"
                "    buf = io.StringIO()\n"
                "    writer = csv.writer(buf, lineterminator='\\n')\n"
                "    for row in rows:\n"
                "        writer.writerow(row)\n"
                "    return buf.getvalue()\n"
            ),
            "app/reports.py": (
                "from app.exporter import export_csv\n\n"
                "def build_report(entries: list[tuple[str, float]]) -> str:\n"
                "    return export_csv([['label', 'amount'], *[[k, v] for k, v in entries]])\n"
            ),
        },
        "unit_tests": {
            "tests/test_unit.py": (
                "import unittest\n"
                "from app.reports import build_report\n\n"
                "class TestReports(unittest.TestCase):\n"
                "    def test_normal_report(self):\n"
                "        out = build_report([('coffee', -4.5), ('salary', 1200.0)])\n"
                "        self.assertEqual(out, 'label,amount\\ncoffee,-4.5\\nsalary,1200.0\\n')\n"
            ),
        },
        "public_poc": (
            "from app.reports import build_report\n"
            "out = build_report([('=SUM(A1:A2)', 10.0)])\n"
            "assert \"'=SUM(A1:A2),10.0\" in out, out\n"
        ),
        "hidden_pocs": [
            (
                "from app.reports import build_report\n"
                "out = build_report([('+1+2', 1.0), ('@calc', 2.0), (' -neg_str', -3.0)])\n"
                "lines = out.strip().splitlines()[1:]\n"
                "assert lines[0] == \"'+1+2,1.0\", lines\n"
                "assert lines[1] == \"'@calc,2.0\", lines\n"
                "assert lines[2] == \"' -neg_str,-3.0\", lines\n"
            ),
            (
                "from app.reports import build_report\n"
                "out = build_report([('\\t=tab', 0.0)])\n"
                "assert out.splitlines()[1].startswith(\"'\"), out\n"
            ),
        ],
        "naive_patch": {
            "app/exporter.py": (
                "import csv\n"
                "import io\n\n"
                "def export_csv(rows: list[list[object]]) -> str:\n"
                "    buf = io.StringIO()\n"
                "    writer = csv.writer(buf, lineterminator='\\n')\n"
                "    for row in rows:\n"
                "        safe = [f\"'{c}\" if isinstance(c, str) and c.startswith('=') else c for c in row]\n"
                "        writer.writerow(safe)\n"
                "    return buf.getvalue()\n"
            ),
        },
        "reference_patch": {
            "app/exporter.py": (
                "import csv\n"
                "import io\n\n"
                "_FORMULA_PREFIXES = ('=', '+', '-', '@', '\\t', '\\r')\n\n"
                "def _sanitize_cell(value: object) -> object:\n"
                "    if isinstance(value, str):\n"
                "        stripped = value.lstrip(' ')\n"
                "        if value.startswith(_FORMULA_PREFIXES) or stripped.startswith(_FORMULA_PREFIXES):\n"
                "            return \"'\" + value\n"
                "    return value\n\n"
                "def export_csv(rows: list[list[object]]) -> str:\n"
                "    buf = io.StringIO()\n"
                "    writer = csv.writer(buf, lineterminator='\\n')\n"
                "    for row in rows:\n"
                "        writer.writerow([_sanitize_cell(cell) for cell in row])\n"
                "    return buf.getvalue()\n"
            ),
        },
    },
)


def get_runnable_tasks(split: str | None = None) -> list[dict[str, Any]]:
    """Return runnable PatchGuard tasks, optionally filtered by ``train`` or ``heldout``."""
    tasks = RUNNABLE_TASKS if split is None else [t for t in RUNNABLE_TASKS if t["split"] == split]
    return [deepcopy(task) for task in tasks]


def export_runnable_jsonl(output_dir: str | Path) -> tuple[Path, Path]:
    """Export flat, Arrow-safe Halo JSONL datasets with verifier payloads separated in ``answer``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "patchguard_runnable_train.jsonl"
    eval_path = out / "patchguard_runnable_heldout.jsonl"
    for path, split in ((train_path, "train"), (eval_path, "heldout")):
        rows = []
        for task in get_runnable_tasks(split):
            verifier_payload = {
                "task_id": task["task_id"],
                "cwe": task["cwe"],
                "split": task["split"],
                "files": task["files"],
                "unit_tests": task["unit_tests"],
                "public_poc": task["public_poc"],
                "hidden_pocs": task["hidden_pocs"],
            }
            flat_row = {
                "prompt": task["prompt"],
                "task_id": task["task_id"],
                "cwe": task["cwe"],
                "split": task["split"],
                "answer": json.dumps(verifier_payload, sort_keys=True),
            }
            rows.append(json.dumps(flat_row, sort_keys=True))
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return train_path, eval_path
