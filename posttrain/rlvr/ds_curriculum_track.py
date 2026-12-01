"""Progressive 4-Stage Data Structures & Lazy Graph RLVR Curriculum (Jack's Flagship Track).

Implements the full un-simplified 4-stage Data Structures progression across Python, C, C++, Rust,
and Go inside ``bwrap`` (no Java, no generic scraped boilerplate):

- **Stage 1A (``queue_scheduler_sim``):** Clean FIFO Queue + discrete-event multi-counter scheduler
  (DMV / check-in desk arrivals, wait times, max queue length).
- **Stage 1B (``pq_scheduler_aging``):** Upgrade Stage 1A to a Binary Min-Heap Priority Queue with
  anti-starvation aging (verifying both exact schedule & priority wait-time improvement).
- **Stage 2 (``BalancedBSTEnv``):** Generic ``BST`` (``insert``, ``find``, ``contains``, ``height``,
  ``build_balanced``, ``compares``) with structural invariant tests catching subtle bugs (duplicate
  inserts, linear scan, height counting nodes instead of edges, returning search key instead of
  stored object, mutating input list, unbalanced height on sorted SCOWL-35 dictionary).
- **Stage 3 (``LazyWordLadderGraphEnv``):** Full un-simplified Lazy Implicit ``WordGraph`` +
  ``WordVertex`` + ``GraphTraversals.bfs`` + recursive ``path`` + ``solve`` over SCOWL-35 3/4/5-letter
  dictionaries — with behavioral & structural anti-bug verification modeled on real failure modes
  (``visit_on_dequeue``, ``solve_unbalanced``, ``expand_no_complete``, ``expand_sets_parent``,
  ``getvertex_fresh``, ``dfs``, ``no_visited``, ``path_reversed``, plus shortest-ladder checking).
- **Stage 4 (``word_ladder_weighted_lazy``):** Multi-language (C/C++/Python/Rust/Go) scale-up over
  SCOWL-35 5-letter vocabulary: batch unweighted + letter-distance weighted ladders using lazy
  graph reuse + A*/Dijkstra under strict wall/CPU/RSS budgets.
"""

from __future__ import annotations

import collections
import dataclasses
import heapq
import json
import math
import pathlib
import random
import sys
import tempfile
from typing import Any

from .algos_multilang import (
    ALGO_CATALOG,
    AlgoProblem,
    _clean_display_cmd,
    measure_code_readability,
    resolve_best_compiler,
)
from .common import ControlCase, ControlReport, GradeOutcome, SandboxRunner, TaskSpec, verify_controls

_SCOWL_DIR = pathlib.Path(__file__).with_name("data") / "scowl35"
_FNV_OFF = 14695981039346656037
_FNV_PRI = 1099511628211
_M64 = (1 << 64) - 1


def _fnv(vals) -> int:
    h = _FNV_OFF
    for v in vals:
        h = ((h ^ (v & _M64)) * _FNV_PRI) & _M64
    return h


def load_scowl_words(length: int) -> list[str]:
    """Load sorted unique lowercase SCOWL-35 dictionary words for ``length`` in {3, 4, 5}."""
    path = _SCOWL_DIR / f"words{length}-scowl35.txt"
    words = sorted({ln.strip().lower() for ln in path.read_text(encoding="utf-8").splitlines() if len(ln.strip()) == length and ln.strip().isalpha()})
    return words


# ===========================================================================
# Stage 1A: FIFO Queue Discrete-Event Multi-Desk Scheduler (ALGO_CATALOG)
# ===========================================================================


def _gen_queue_sched(rng: random.Random, n: int, variant: str) -> str:
    n = max(4, n)
    desks = 2 if variant == "tight_bottleneck" else 3
    t = 0
    lines = [f"{desks} {n}"]
    for i in range(n):
        t += rng.randint(0, 3 if variant == "tight_bottleneck" else 5)
        svc = rng.randint(2, 12)
        lines.append(f"{i} {t} {svc}")
    return "\n".join(lines) + "\n"


def _oracle_queue_sched(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    desks, n = toks[0], toks[1]
    tasks = [(toks[2 + 3 * i + 1], toks[2 + 3 * i], toks[2 + 3 * i + 2]) for i in range(n)]
    # Sort by (arrival_time, id)
    tasks.sort()
    # Min-heap of desk_free_time (FIFO order strictly preserved by assigning earliest-free desk to each arrival)
    free_at = [0] * desks
    heapq.heapify(free_at)
    tot_wait = 0
    max_wait = 0
    starts: list[tuple[int, int]] = []
    # Also compute exact max waiting queue length at any arrival instant.
    wait_intervals: list[tuple[int, int]] = []
    for arr, tid, svc in tasks:
        avail = heapq.heappop(free_at)
        start = arr if arr >= avail else avail
        wait = start - arr
        tot_wait += wait
        if wait > max_wait:
            max_wait = wait
        if wait > 0:
            wait_intervals.append((arr, start))
        heapq.heappush(free_at, start + svc)
        starts.append((start, tid))
    # Max simultaneous waiting tasks in [arr, start)
    events: list[tuple[int, int]] = []
    for a, s in wait_intervals:
        events.append((a, 1))
        events.append((s, -1))
    events.sort(key=lambda e: (e[0], e[1]))  # departures (-1) before arrivals (+1) at same tick
    cur_q = max_q = 0
    for _, delta in events:
        cur_q += delta
        if cur_q > max_q:
            max_q = cur_q
    starts.sort()
    order_hash = _fnv(tid for _, tid in starts)
    return f"{tot_wait} {max_wait} {max_q} {order_hash}\n"


_QUEUE_SCHED_PY = r"""
import heapq, sys

def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    desks, n = toks[0], toks[1]
    tasks = sorted((toks[3 + 3*i], toks[2 + 3*i], toks[4 + 3*i]) for i in range(n))
    free_at = [0] * desks
    heapq.heapify(free_at)
    tot_wait = max_wait = 0
    starts = []
    events = []
    for arr, tid, svc in tasks:
        avail = heapq.heappop(free_at)
        st = arr if arr >= avail else avail
        w = st - arr
        tot_wait += w
        if w > max_wait: max_wait = w
        if w > 0: events.append((arr, 1)); events.append((st, -1))
        heapq.heappush(free_at, st + svc)
        starts.append((st, tid))
    events.sort(key=lambda e: (e[0], e[1]))
    cur_q = max_q = 0
    for _, d in events:
        cur_q += d
        if cur_q > max_q: max_q = cur_q
    starts.sort()
    h, mask = 14695981039346656037, (1 << 64) - 1
    for _, tid in starts: h = ((h ^ tid) * 1099511628211) & mask
    sys.stdout.write(f"{tot_wait} {max_wait} {max_q} {h}\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# Stage 1B: Priority Queue Scheduler with Starvation Aging (ALGO_CATALOG)
# ===========================================================================


def _gen_pq_sched(rng: random.Random, n: int, variant: str) -> str:
    n = max(4, min(1500, n))
    desks = 2
    quantum = 6 if variant == "fast_aging" else 12
    t = 0
    lines = [f"{desks} {quantum} {n}"]
    for i in range(n):
        t += rng.randint(0, 3)
        svc = rng.randint(3, 10)
        prio = rng.randint(0, 5)  # 0 = highest urgency, 5 = lowest
        lines.append(f"{i} {t} {svc} {prio}")
    return "\n".join(lines) + "\n"


def _oracle_pq_sched(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    desks, quantum, n = toks[0], toks[1], toks[2]
    # (arr, id, svc, base_prio)
    tasks = sorted((toks[4 + 4 * i], toks[3 + 4 * i], toks[5 + 4 * i], toks[6 + 4 * i]) for i in range(n))
    # Event-driven simulation: whenever a desk is free and waiting tasks exist, pick task minimizing
    # (eff_prio = max(0, base_prio - (now - arr)//quantum), arr, id).
    desk_free = [0] * desks
    heapq.heapify(desk_free)
    waiting: list[tuple[int, int, int, int]] = []
    idx = 0
    tot_wait = 0
    hi_wait = 0  # wait for base_prio == 0
    max_wait = 0
    done_order: list[int] = []

    while idx < n or waiting:
        if not waiting:
            next_t = max(desk_free[0], tasks[idx][0])
            # Advance any desks free before next_t up to next_t? No, earliest free desk handles it at next_t!
            while idx < n and tasks[idx][0] <= next_t:
                waiting.append(tasks[idx])
                idx += 1
            now = next_t
        else:
            now = desk_free[0]
            while idx < n and tasks[idx][0] <= now:
                waiting.append(tasks[idx])
                idx += 1
        avail = heapq.heappop(desk_free)
        start = now if now >= avail else avail
        while idx < n and tasks[idx][0] <= start:
            waiting.append(tasks[idx])
            idx += 1
        # Pick best aged priority task
        best_i = 0
        best_key = None
        for i, (arr, tid, _svc, bp) in enumerate(waiting):
            eff = max(0, bp - (start - arr) // quantum)
            key = (eff, arr, tid)
            if best_key is None or key < best_key:
                best_key = key
                best_i = i
        arr, tid, svc, bp = waiting.pop(best_i)
        w = start - arr
        tot_wait += w
        if bp == 0:
            hi_wait += w
        if w > max_wait:
            max_wait = w
        done_order.append(tid)
        heapq.heappush(desk_free, start + svc)
    return f"{tot_wait} {hi_wait} {max_wait} {_fnv(done_order)}\n"


_PQ_SCHED_PY = r"""
import heapq, sys

def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    desks, q, n = toks[0], toks[1], toks[2]
    tasks = sorted((toks[4 + 4*i], toks[3 + 4*i], toks[5 + 4*i], toks[6 + 4*i]) for i in range(n))
    desk_free = [0] * desks
    heapq.heapify(desk_free)
    waiting = []
    idx = tot_wait = hi_wait = max_wait = 0
    h, mask = 14695981039346656037, (1 << 64) - 1
    while idx < n or waiting:
        avail = heapq.heappop(desk_free)
        start = avail if waiting else max(avail, tasks[idx][0])
        while idx < n and tasks[idx][0] <= start:
            waiting.append(tasks[idx]); idx += 1
        best_i = min(range(len(waiting)), key=lambda i: (max(0, waiting[i][3] - (start - waiting[i][0]) // q), waiting[i][0], waiting[i][1]))
        arr, tid, svc, bp = waiting.pop(best_i)
        w = start - arr
        tot_wait += w
        if bp == 0: hi_wait += w
        if w > max_wait: max_wait = w
        h = ((h ^ tid) * 1099511628211) & mask
        heapq.heappush(desk_free, start + svc)
    sys.stdout.write(f"{tot_wait} {hi_wait} {max_wait} {h}\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# Stage 2: Balanced BST with Structural & Complexity Invariant Grader
# ===========================================================================

REFERENCE_BST_PY = r'''
"""Generic Balanced Binary Search Tree (Stage 2 of the Progressive DS Curriculum)."""
from __future__ import annotations
from typing import Generic, Sequence, TypeVar

T = TypeVar("T")


class _Node(Generic[T]):
    __slots__ = ("value", "left", "right")

    def __init__(self, value: T) -> None:
        self.value: T = value
        self.left: _Node[T] | None = None
        self.right: _Node[T] | None = None


class BST(Generic[T]):
    """Generic BST supporting recursive insert, find, contains, edge-height, build_balanced, and compare counting."""

    def __init__(self) -> None:
        self._root: _Node[T] | None = None
        self._size: int = 0
        self._compares: int = 0

    def size(self) -> int:
        return self._size

    def compares(self) -> int:
        return self._compares

    def contains(self, value: T) -> bool:
        return self.find(value) is not None

    def insert(self, value: T) -> None:
        if value is None:
            raise ValueError("BST cannot store None")
        self._root = self._insert_rec(self._root, value)

    def _insert_rec(self, node: _Node[T] | None, value: T) -> _Node[T]:
        if node is None:
            self._size += 1
            return _Node(value)
        if value < node.value:  # type: ignore[operator]
            node.left = self._insert_rec(node.left, value)
        elif value > node.value:  # type: ignore[operator]
            node.right = self._insert_rec(node.right, value)
        return node

    def find(self, value: T) -> T | None:
        if value is None:
            raise ValueError("BST cannot search None")
        cur = self._root
        while cur is not None:
            self._compares += 1
            if value < cur.value:  # type: ignore[operator]
                cur = cur.left
            elif value > cur.value:  # type: ignore[operator]
                cur = cur.right
            else:
                return cur.value
        return None

    def height(self) -> int:
        """Number of edges on the longest root-to-leaf path (0 for empty or single-node tree)."""
        if self._root is None:
            return 0
        return self._height_rec(self._root)

    def _height_rec(self, node: _Node[T]) -> int:
        h = 0
        if node.left is not None:
            h = max(h, 1 + self._height_rec(node.left))
        if node.right is not None:
            h = max(h, 1 + self._height_rec(node.right))
        return h

    @classmethod
    def build_balanced(cls, sorted_items: Sequence[T]) -> BST[T]:
        """Build a balanced BST from a sorted duplicate-free sequence without mutating ``sorted_items``."""
        tree: BST[T] = cls()

        def build(lo: int, hi: int) -> _Node[T] | None:
            if lo > hi:
                return None
            mid = (lo + hi) // 2
            nd = _Node(sorted_items[mid])
            nd.left = build(lo, mid - 1)
            nd.right = build(mid + 1, hi)
            return nd

        tree._root = build(0, len(sorted_items) - 1)
        tree._size = len(sorted_items)
        return tree
'''.strip()


_BST_HARNESS_PY = r'''
import json, pathlib, sys
import candidate

BST = candidate.BST
words4 = [ln.strip().lower() for ln in pathlib.Path("words4.txt").read_text().splitlines() if len(ln.strip()) == 4]

checks = {}

# 1. Empty & single-node edge height (catches height_counts_nodes, height_empty_minus_one)
t0 = BST()
assert t0.size() == 0 and t0.height() == 0, f"empty tree size={t0.size()} height={t0.height()}"
t0.insert("m")
assert t0.size() == 1 and t0.height() == 0, f"1-node tree size={t0.size()} height={t0.height()}"
t0.insert("m")  # duplicate ignored (catches insert_duplicates)
assert t0.size() == 1, f"duplicate increased size to {t0.size()}"
t0.insert("a")
t0.insert("z")
assert t0.size() == 3 and t0.height() == 1, f"3-node balanced height={t0.height()}"
t0.insert("aa")
assert t0.height() == 2, f"left-skew height={t0.height()}"
checks["height_and_duplicates"] = True

# 2. Stored object identity on find() (catches find_returns_argument)
class Tag:
    def __init__(self, key, payload): self.key, self.payload = key, payload
    def __lt__(self, other): return self.key < other.key
    def __gt__(self, other): return self.key > other.key
    def __eq__(self, other): return self.key == other.key

t_obj = BST()
stored = Tag("cold", "STORED_SENTINEL")
t_obj.insert(stored)
probe = Tag("cold", "PROBE_ARG")
found = t_obj.find(probe)
assert found is stored and found.payload == "STORED_SENTINEL", "find() must return the stored object, not the query argument"
assert t_obj.find(Tag("missing", "")) is None, "find() on missing key must return None"
checks["stored_object_identity"] = True

# 3. Null/None rejection
for fn_name in ("insert", "find"):
    raised = False
    try:
        getattr(t0, fn_name)(None)
    except (ValueError, TypeError):
        raised = True
    assert raised, f"{fn_name}(None) must raise ValueError/TypeError"
checks["null_guards"] = True

# 4. build_balanced must NOT mutate caller list, must include first & last, and achieve O(log N) height + compares!
orig_copy = list(words4)
bal = BST.build_balanced(orig_copy)
assert orig_copy == words4, "build_balanced mutated caller list!"
assert bal.size() == len(words4), f"size mismatch {bal.size()} != {len(words4)}"
assert bal.height() <= 11, f"balanced height too tall: {bal.height()}"
assert bal.contains(words4[0]) and bal.contains(words4[-1]), "build_balanced dropped first or last element"
assert not bal.contains("zzzz"), "contains('zzzz') falsely True"
c_before = bal.compares()
assert c_before > 0, "find()/contains() must increment compares()"
for pos in range(4):
    for ch in "abcdefghijklmnopqrstuvwxyz":
        cand = "cold"[:pos] + ch + "cold"[pos+1:]
        if cand != "cold":
            bal.contains(cand)
c_100 = bal.compares() - c_before
assert 500 <= c_100 <= 1600, f"100 balanced lookups took {c_100} compares (expected ~1000, not linear or uncounted)"
checks["balanced_scowl_compares"] = c_100
checks["balanced_height"] = bal.height()

# 5. Compare vs skewed subset (200 sorted words inserted in-order -> height 199)
skew = BST()
for w in words4[:200]:
    skew.insert(w)
assert skew.size() == 200 and skew.height() == 199, f"in-order skewed height={skew.height()}"
assert skew.compares() == 0, "insert() should not inflate find compares() counter"
checks["skew_height"] = skew.height()

print(json.dumps({"ok": True, "checks": checks}))
'''.strip()


class BalancedBSTEnv:
    """Stage 2 RLVR verifier for Jack's generic Balanced BST against SCOWL-35 + structural invariants."""

    def __init__(self, *, runner: SandboxRunner | None = None) -> None:
        self.runner = runner or SandboxRunner(core=0, allow_fallback=True)

    def make_task(self, *, seed: int = 20261127) -> TaskSpec:
        prompt = (
            "Stage 2 (Data Structures Curriculum): Implement a clean, generic Binary Search Tree `BST` in **PYTHON** (`candidate.py`).\n\n"
            "Required class & methods (note: `size`, `compares`, `height` MUST be callable methods—store internal fields as `_size`/`_compares` so they do not shadow methods!):\n"
            "- `BST()`: empty tree with `size() -> int`, `compares() -> int` (counts node comparisons inside `find`), `height() -> int` "
            "(number of EDGES on longest root-to-leaf path; MUST return `0` for BOTH an empty tree AND a single-node tree).\n"
            "- `insert(value)`: inserts in BST order (ignoring duplicates; raises `ValueError` on `None`; does not increment `find` compares).\n"
            "- `find(value)`: returns the **stored object** equal to `value` (or `None` if absent; raises `ValueError` on `None`), incrementing `compares()` per node visited.\n"
            "- `contains(value) -> bool`: returns `self.find(value) is not None`.\n"
            "- `@classmethod build_balanced(cls, sorted_items) -> BST`: recursively builds an O(log N)-height balanced BST from a sorted duplicate-free list without mutating `sorted_items`.\n\n"
            "Graded inside `bwrap` on structural invariants, stored-object identity, edge-height accuracy, and balanced SCOWL-35 dictionary comparison counts."
        )
        return TaskSpec(
            task_id=f"curriculum:stage2_balanced_bst:{seed}",
            family="ds_curriculum_bst",
            prompt=prompt,
            metadata={"stage": "2_bst", "seed": seed},
            corpus_source="public:scowl35",
        )

    def grade(self, task: TaskSpec, source_code: str) -> GradeOutcome:
        with tempfile.TemporaryDirectory(prefix="rlvr_bst_") as tmp:
            wd = pathlib.Path(tmp)
            (wd / "candidate.py").write_text(source_code, encoding="utf-8")
            (wd / "harness.py").write_text(_BST_HARNESS_PY, encoding="utf-8")
            (wd / "words4.txt").write_text("\n".join(load_scowl_words(4)) + "\n", encoding="utf-8")
            py_spec = resolve_best_compiler("python")
            res = self.runner.run(
                (py_spec.run_argv[0], "-s", "-E", "harness.py"),
                workdir=wd,
                timeout_s=5.0,
                mem_limit_mb=512,
                pin_core=True,
                writable_workdir=False,
                measure_rusage=True,
            )
            if res.timed_out or res.returncode != 0:
                err = (res.stderr + res.stdout).decode("utf-8", errors="replace").strip()
                return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=err[-300:])
            payload = json.loads(res.stdout.decode("utf-8").strip().splitlines()[-1])
            read_stats = measure_code_readability(source_code, "python")
            reward = round(0.90 + 0.10 * float(read_stats["readability_score"]), 6)
            return GradeOutcome(
                task_id=task.task_id,
                passed=True,
                reward=reward,
                metrics={**payload["checks"], "wall_s": round(res.wall_s, 4), "cpu_s": round(res.cpu_s, 4), **read_stats},
                diagnostics="ok",
            )

    def run_planted_controls(self) -> ControlReport:
        task = self.make_task()
        bad_height = REFERENCE_BST_PY.replace("h = 0", "h = 1")
        bad_find_arg = REFERENCE_BST_PY.replace("return cur.value", "return value")
        bad_unbal = REFERENCE_BST_PY.replace(
            "tree._root = build(0, len(sorted_items) - 1)\n        tree._size = len(sorted_items)",
            "for x in sorted_items:\n            tree.insert(x)",
        )
        controls = [
            ControlCase(name="bst:reference_clean", submission=REFERENCE_BST_PY, expect_passed=True, min_reward=0.95),
            ControlCase(name="bst:height_counts_nodes", submission=bad_height, expect_passed=False, max_reward=0.0),
            ControlCase(name="bst:find_returns_argument", submission=bad_find_arg, expect_passed=False, max_reward=0.0),
            ControlCase(name="bst:unbalanced_build", submission=bad_unbal, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls("curriculum:stage2_balanced_bst", lambda s: self.grade(task, s), controls)


# ===========================================================================
# Stage 2B: Self-Balancing Tree Permutations for Free (AVL, Red-Black, 2-3 Tree)
# Same invariant grader tests sorted in-order insertion of all 1,878 SCOWL-35 words!
# ===========================================================================

REFERENCE_AVL_TREE_PY = r'''
"""Self-Balancing AVL Tree conforming to the unified OrderedTree contract (survives sorted inserts in O(log N) height)."""
from __future__ import annotations
from typing import Generic, Sequence, TypeVar

T = TypeVar("T")


class _AVLNode(Generic[T]):
    __slots__ = ("value", "left", "right", "h")

    def __init__(self, value: T) -> None:
        self.value: T = value
        self.left: _AVLNode[T] | None = None
        self.right: _AVLNode[T] | None = None
        self.h: int = 1


def _nh(n: _AVLNode[Any] | None) -> int:
    return n.h if n is not None else 0


def _upd(n: _AVLNode[Any]) -> None:
    lh, rh = _nh(n.left), _nh(n.right)
    n.h = (lh if lh >= rh else rh) + 1


def _rot_right(y: _AVLNode[T]) -> _AVLNode[T]:
    x = y.left
    assert x is not None
    y.left = x.right
    x.right = y
    _upd(y)
    _upd(x)
    return x


def _rot_left(x: _AVLNode[T]) -> _AVLNode[T]:
    y = x.right
    assert y is not None
    x.right = y.left
    y.left = x
    _upd(x)
    _upd(y)
    return y


class BST(Generic[T]):
    """Self-balancing AVL Tree drop-in implementing the OrderedTree / BST contract."""

    def __init__(self) -> None:
        self._root: _AVLNode[T] | None = None
        self._size: int = 0
        self._compares: int = 0

    def size(self) -> int:
        return self._size

    def compares(self) -> int:
        return self._compares

    def contains(self, value: T) -> bool:
        return self.find(value) is not None

    def height(self) -> int:
        return 0 if self._root is None else self._root.h - 1

    def insert(self, value: T) -> None:
        if value is None:
            raise ValueError("AVL tree cannot store None")
        self._root = self._ins(self._root, value)

    def _ins(self, node: _AVLNode[T] | None, value: T) -> _AVLNode[T]:
        if node is None:
            self._size += 1
            return _AVLNode(value)
        if value < node.value:  # type: ignore[operator]
            node.left = self._ins(node.left, value)
        elif value > node.value:  # type: ignore[operator]
            node.right = self._ins(node.right, value)
        else:
            return node
        _upd(node)
        bf = _nh(node.left) - _nh(node.right)
        if bf > 1:
            assert node.left is not None
            if value > node.left.value:  # type: ignore[operator]
                node.left = _rot_left(node.left)
            return _rot_right(node)
        if bf < -1:
            assert node.right is not None
            if value < node.right.value:  # type: ignore[operator]
                node.right = _rot_right(node.right)
            return _rot_left(node)
        return node

    def find(self, value: T) -> T | None:
        if value is None:
            raise ValueError("AVL tree cannot search None")
        cur = self._root
        while cur is not None:
            self._compares += 1
            if value < cur.value:  # type: ignore[operator]
                cur = cur.left
            elif value > cur.value:  # type: ignore[operator]
                cur = cur.right
            else:
                return cur.value
        return None

    @classmethod
    def build_balanced(cls, sorted_items: Sequence[T]) -> BST[T]:
        t: BST[T] = cls()
        for x in sorted_items:
            t.insert(x)
        return t
'''.strip()

REFERENCE_REDBLACK_TREE_PY = r'''
"""Left-Leaning Red-Black Tree (2-3 tree isomorphism) implementing the unified OrderedTree / BST contract."""
from __future__ import annotations
from typing import Generic, Sequence, TypeVar

T = TypeVar("T")


class _RBNode(Generic[T]):
    __slots__ = ("value", "left", "right", "red")

    def __init__(self, value: T, red: bool = True) -> None:
        self.value: T = value
        self.left: _RBNode[T] | None = None
        self.right: _RBNode[T] | None = None
        self.red: bool = red


def _is_red(n: _RBNode[Any] | None) -> bool:
    return n is not None and n.red


def _rot_left(h: _RBNode[T]) -> _RBNode[T]:
    x = h.right
    assert x is not None
    h.right = x.left
    x.left = h
    x.red = h.red
    h.red = True
    return x


def _rot_right(h: _RBNode[T]) -> _RBNode[T]:
    x = h.left
    assert x is not None
    h.left = x.right
    x.right = h
    x.red = h.red
    h.red = True
    return x


def _flip(h: _RBNode[Any]) -> None:
    h.red = not h.red
    if h.left is not None:
        h.left.red = not h.left.red
    if h.right is not None:
        h.right.red = not h.right.red


class BST(Generic[T]):
    """Self-balancing Left-Leaning Red-Black Tree drop-in implementing the OrderedTree / BST contract."""

    def __init__(self) -> None:
        self._root: _RBNode[T] | None = None
        self._size: int = 0
        self._compares: int = 0

    def size(self) -> int:
        return self._size

    def compares(self) -> int:
        return self._compares

    def contains(self, value: T) -> bool:
        return self.find(value) is not None

    def height(self) -> int:
        if self._root is None:
            return 0
        def rec(n: _RBNode[T]) -> int:
            h = 0
            if n.left is not None:
                h = max(h, 1 + rec(n.left))
            if n.right is not None:
                h = max(h, 1 + rec(n.right))
            return h
        return rec(self._root)

    def insert(self, value: T) -> None:
        if value is None:
            raise ValueError("Red-Black tree cannot store None")
        self._root = self._ins(self._root, value)
        self._root.red = False

    def _ins(self, h: _RBNode[T] | None, value: T) -> _RBNode[T]:
        if h is None:
            self._size += 1
            return _RBNode(value, red=True)
        if value < h.value:  # type: ignore[operator]
            h.left = self._ins(h.left, value)
        elif value > h.value:  # type: ignore[operator]
            h.right = self._ins(h.right, value)
        else:
            return h
        if _is_red(h.right) and not _is_red(h.left):
            h = _rot_left(h)
        if _is_red(h.left) and h.left is not None and _is_red(h.left.left):
            h = _rot_right(h)
        if _is_red(h.left) and _is_red(h.right):
            _flip(h)
        return h

    def find(self, value: T) -> T | None:
        if value is None:
            raise ValueError("Red-Black tree cannot search None")
        cur = self._root
        while cur is not None:
            self._compares += 1
            if value < cur.value:  # type: ignore[operator]
                cur = cur.left
            elif value > cur.value:  # type: ignore[operator]
                cur = cur.right
            else:
                return cur.value
        return None

    @classmethod
    def build_balanced(cls, sorted_items: Sequence[T]) -> BST[T]:
        t: BST[T] = cls()
        for x in sorted_items:
            t.insert(x)
        return t
'''.strip()

REFERENCE_TWO_THREE_TREE_PY = r'''
"""True 2-3 Balanced Tree (B-Tree of order 3, all leaves at uniform depth) implementing the OrderedTree contract."""
from __future__ import annotations
from typing import Generic, Sequence, TypeVar

T = TypeVar("T")


class _Node23(Generic[T]):
    __slots__ = ("keys", "children")

    def __init__(self, keys: list[T], children: list[_Node23[T]] | None = None) -> None:
        self.keys: list[T] = keys
        self.children: list[_Node23[T]] = children if children is not None else []


class BST(Generic[T]):
    """Self-balancing 2-3 Tree drop-in implementing the OrderedTree / BST contract."""

    def __init__(self) -> None:
        self._root: _Node23[T] | None = None
        self._size: int = 0
        self._compares: int = 0

    def size(self) -> int:
        return self._size

    def compares(self) -> int:
        return self._compares

    def contains(self, value: T) -> bool:
        return self.find(value) is not None

    def height(self) -> int:
        if self._root is None:
            return 0
        h = 0
        cur = self._root
        while cur.children:
            h += 1
            cur = cur.children[0]
        return h

    def insert(self, value: T) -> None:
        if value is None:
            raise ValueError("2-3 tree cannot store None")
        if self._root is None:
            self._root = _Node23([value])
            self._size = 1
            return
        split = self._ins(self._root, value)
        if split is not None:
            mid_k, left_n, right_n = split
            self._root = _Node23([mid_k], [left_n, right_n])

    def _ins(self, node: _Node23[T], value: T) -> tuple[T, _Node23[T], _Node23[T]] | None:
        for k in node.keys:
            if value == k:
                return None
        if not node.children:
            idx = 0
            while idx < len(node.keys) and value > node.keys[idx]:  # type: ignore[operator]
                idx += 1
            node.keys.insert(idx, value)
            self._size += 1
            if len(node.keys) == 3:
                return (node.keys[1], _Node23([node.keys[0]]), _Node23([node.keys[2]]))
            return None
        idx = 0
        while idx < len(node.keys) and value > node.keys[idx]:  # type: ignore[operator]
            idx += 1
        split = self._ins(node.children[idx], value)
        if split is None:
            return None
        mid_k, left_n, right_n = split
        node.keys.insert(idx, mid_k)
        node.children[idx : idx + 1] = [left_n, right_n]
        if len(node.keys) == 3:
            left_p = _Node23([node.keys[0]], node.children[:2])
            right_p = _Node23([node.keys[2]], node.children[2:])
            return (node.keys[1], left_p, right_p)
        return None

    def find(self, value: T) -> T | None:
        if value is None:
            raise ValueError("2-3 tree cannot search None")
        cur = self._root
        while cur is not None:
            idx = 0
            for k in cur.keys:
                self._compares += 1
                if value == k:
                    return k
                if value < k:  # type: ignore[operator]
                    break
                idx += 1
            cur = cur.children[idx] if cur.children else None
        return None

    @classmethod
    def build_balanced(cls, sorted_items: Sequence[T]) -> BST[T]:
        t: BST[T] = cls()
        for x in sorted_items:
            t.insert(x)
        return t
'''.strip()


_SELF_BALANCING_HARNESS_PY = r'''
import json, pathlib, sys
import candidate

Tree = candidate.BST
variant = sys.argv[1]
words4 = [ln.strip().lower() for ln in pathlib.Path("words4.txt").read_text().splitlines() if len(ln.strip()) == 4]

# 1. Basic edge-height, duplicate ignore, stored-object identity, None guard
t0 = Tree()
assert t0.size() == 0 and t0.height() == 0
t0.insert("m")
assert t0.size() == 1 and t0.height() == 0
t0.insert("m")
assert t0.size() == 1

class Tag:
    def __init__(self, k, p): self.k, self.p = k, p
    def __lt__(self, o): return self.k < o.k
    def __gt__(self, o): return self.k > o.k
    def __eq__(self, o): return self.k == o.k

tobj = Tree()
stored = Tag("cold", "SENTINEL")
tobj.insert(stored)
got = tobj.find(Tag("cold", "PROBE"))
assert got is stored and got.p == "SENTINEL", "find() must return stored object identity"
assert tobj.find(Tag("nope", "")) is None

for fn in ("insert", "find"):
    ok_err = False
    try: getattr(t0, fn)(None)
    except (ValueError, TypeError): ok_err = True
    assert ok_err, f"{fn}(None) must raise"

# 2. KEY SELF-BALANCING STRESS: Insert ALL 1,878 sorted SCOWL-35 words IN ORDER via insert()!
# An ordinary unbalanced BST hits height=1877 and ~48,385 compares; AVL/RB/2-3 MUST stay O(log N)!
dyn = Tree()
for w in words4:
    dyn.insert(w)
assert dyn.size() == len(words4), f"size={dyn.size()} != {len(words4)}"
assert dyn.contains(words4[0]) and dyn.contains(words4[-1]) and not dyn.contains("zzzz")

max_h = {"avl_tree": 14, "red_black_tree": 22, "two_three_tree": 12}[variant]
h_dyn = dyn.height()
assert h_dyn <= max_h, f"{variant} failed self-balancing on sorted inserts: height={h_dyn} > {max_h}"

c0 = dyn.compares()
for pos in range(4):
    for ch in "abcdefghijklmnopqrstuvwxyz":
        cand = "cold"[:pos] + ch + "cold"[pos+1:]
        if cand != "cold":
            dyn.contains(cand)
c_100 = dyn.compares() - c0
assert 300 <= c_100 <= 2200, f"{variant} compares on 100 lookups out of O(log N) bounds: {c_100}"
print(json.dumps({"ok": True, "variant": variant, "sorted_insert_height": h_dyn, "compares_100": c_100}))
'''.strip()


SELF_BALANCING_VARIANTS: dict[str, tuple[str, str]] = {
    "avl_tree": ("Self-Balancing AVL Tree (LL/RR/LR/RL Rotations)", REFERENCE_AVL_TREE_PY),
    "red_black_tree": ("Self-Balancing Red-Black Tree (Left-Leaning / 2-3 Isomorphism)", REFERENCE_REDBLACK_TREE_PY),
    "two_three_tree": ("Self-Balancing 2-3 Tree (B-Tree Order 3, Uniform Leaf Depth)", REFERENCE_TWO_THREE_TREE_PY),
}


class BalancedTreeVariantsEnv:
    """Reuses the Stage 2 SCOWL-35 invariant grader across AVL, Red-Black, and 2-3 balanced trees for free."""

    def __init__(self, *, runner: SandboxRunner | None = None) -> None:
        self.runner = runner or SandboxRunner(core=0, allow_fallback=True)

    def make_task(self, variant: str = "avl_tree", *, seed: int = 20261127) -> TaskSpec:
        if variant not in SELF_BALANCING_VARIANTS:
            raise KeyError(f"Unknown tree variant {variant!r}; expected one of {tuple(SELF_BALANCING_VARIANTS)}")
        title, _ = SELF_BALANCING_VARIANTS[variant]
        prompt = (
            f"Stage 2B (Balanced Tree Permutation — {title}): Implement a dynamic self-balancing `{title}` "
            f"in **PYTHON** (`candidate.py`). The exported class MUST be named `BST` and conform to the exact Stage 2 OrderedTree contract "
            f"(`insert`, `find` returning stored object identity, `contains`, callable methods `height() -> int` returning `0` for empty and 1-node trees, "
            f"`size() -> int`, `compares() -> int`, `@classmethod build_balanced(cls, sorted_items)`).\n\n"
            f"Critical invariant: Inserting all **1,878 sorted SCOWL-35 4-letter words in ascending order via `insert()`** "
            f"MUST remain O(log N) balanced (NOT degenerate height 1,877!) and serve 100 neighbor lookups in O(log N) compares."
        )
        return TaskSpec(
            task_id=f"curriculum:stage2b_{variant}:{seed}",
            family="ds_curriculum_tree_variants",
            prompt=prompt,
            metadata={"variant": variant, "seed": seed},
            corpus_source="public:scowl35",
        )

    def grade(self, task: TaskSpec, source_code: str) -> GradeOutcome:
        variant = str(task.metadata["variant"])
        with tempfile.TemporaryDirectory(prefix=f"rlvr_{variant}_") as tmp:
            wd = pathlib.Path(tmp)
            (wd / "candidate.py").write_text(source_code, encoding="utf-8")
            (wd / "harness.py").write_text(_SELF_BALANCING_HARNESS_PY, encoding="utf-8")
            (wd / "words4.txt").write_text("\n".join(load_scowl_words(4)) + "\n", encoding="utf-8")
            py_spec = resolve_best_compiler("python")
            res = self.runner.run(
                (py_spec.run_argv[0], "-s", "-E", "harness.py", variant),
                workdir=wd,
                timeout_s=5.0,
                mem_limit_mb=512,
                pin_core=True,
                writable_workdir=False,
                measure_rusage=True,
            )
            if res.timed_out or res.returncode != 0:
                err = (res.stderr + res.stdout).decode("utf-8", errors="replace").strip()
                return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=err[-300:])
            payload = json.loads(res.stdout.decode("utf-8").strip().splitlines()[-1])
            read_stats = measure_code_readability(source_code, "python")
            reward = round(0.90 + 0.10 * float(read_stats["readability_score"]), 6)
            return GradeOutcome(
                task_id=task.task_id,
                passed=True,
                reward=reward,
                metrics={**payload, "wall_s": round(res.wall_s, 4), "cpu_s": round(res.cpu_s, 4), **read_stats},
                diagnostics="ok",
            )

    def run_planted_controls(self) -> ControlReport:
        """Verify AVL, Red-Black, and 2-3 Tree all pass sorted SCOWL-35 stress while plain unbalanced BST fails!"""
        controls: list[ControlCase] = []
        for variant, (_, ref_src) in SELF_BALANCING_VARIANTS.items():
            t = self.make_task(variant)
            controls.append(ControlCase(name=f"{variant}:reference", submission=(t, ref_src), expect_passed=True, min_reward=0.95))
            # Plain unbalanced BST MUST fail self-balancing sorted-insert stress!
            controls.append(ControlCase(name=f"{variant}:plain_unbalanced_bst_rejected", submission=(t, REFERENCE_BST_PY), expect_passed=False, max_reward=0.0))
        return verify_controls("curriculum:stage2b_tree_variants", lambda item: self.grade(item[0], item[1]), controls)


# ===========================================================================
# Stage 3 (Flagship): Lazy Implicit Word-Ladder Graph + BFS (Jack's Full Project)
# ===========================================================================

REFERENCE_LAZY_LADDER_PY = (
    REFERENCE_BST_PY
    + "\n\n"
    + r'''
from collections import deque


def one_letter_changes(word: str) -> list[str]:
    """Generate all 25*len(word) 1-letter-off lowercase candidates."""
    out: list[str] = []
    for i, orig in enumerate(word):
        prefix, suffix = word[:i], word[i + 1 :]
        for code in range(97, 123):
            ch = chr(code)
            if ch != orig:
                out.append(prefix + ch + suffix)
    return out


class WordVertex:
    """One canonical word node in the lazily populated WordGraph."""

    __slots__ = ("word", "parent", "neighbors", "complete", "step_count")

    def __init__(self, word: str, parent: WordVertex | None = None) -> None:
        self.word: str = word
        self.parent: WordVertex | None = parent
        self.neighbors: list[WordVertex] = []
        self.complete: bool = False
        self.step_count: int = 0 if parent is None else parent.step_count + 1

    def degree(self) -> int:
        return len(self.neighbors)

    def __lt__(self, other: WordVertex) -> bool:
        return self.word < other.word

    def __gt__(self, other: WordVertex) -> bool:
        return self.word > other.word

    def __eq__(self, other: object) -> bool:
        return isinstance(other, WordVertex) and self.word == other.word

    def __str__(self) -> str:
        return self.word


class WordGraph:
    """Lazily populated word-ladder graph backed by balanced dictionary BST and canonical vertex BST."""

    def __init__(self, dictionary: BST[str]) -> None:
        self.dictionary: BST[str] = dictionary
        self.vertices: BST[WordVertex] = BST()
        self.expansions: int = 0

    def get_vertex(self, word: str) -> WordVertex | None:
        return self.vertices.find(WordVertex(word, None))

    def add_vertex(self, word: str, parent: WordVertex | None = None) -> WordVertex:
        existing = self.get_vertex(word)
        if existing is not None:
            return existing
        v = WordVertex(word, parent)
        self.vertices.insert(v)
        return v

    def expand(self, v: WordVertex) -> list[WordVertex]:
        """Lazily materialize and cache 1-letter-off dictionary neighbors of ``v`` without mutating neighbor parents."""
        if v.complete:
            return v.neighbors
        self.expansions += 1
        for cand in one_letter_changes(v.word):
            if not self.dictionary.contains(cand):
                continue
            nb = self.get_vertex(cand)
            if nb is None:
                nb = self.add_vertex(cand, None)
            v.neighbors.append(nb)
        v.complete = True
        return v.neighbors


def bfs(graph: WordGraph, start: str, target: str) -> WordVertex | None:
    """Breadth-first shortest ladder search marking vertices known ON ENQUEUE (never on dequeue)."""
    q: deque[WordVertex] = deque()
    known: BST[WordVertex] = BST()
    first = graph.get_vertex(start)
    if first is None:
        first = graph.add_vertex(start, None)
    first.parent = None
    first.step_count = 0
    known.insert(first)
    q.append(first)
    while q:
        cur = q.popleft()
        if cur.word == target:
            return cur
        for nb in graph.expand(cur):
            if known.contains(nb):
                continue
            nb.parent = cur
            nb.step_count = cur.step_count + 1
            known.insert(nb)
            q.append(nb)
    return None


def reconstruct_path(end: WordVertex | None) -> list[str]:
    """Reconstruct path from start to ``end`` following parent links."""
    if end is None:
        return []
    words: list[str] = []
    cur: WordVertex | None = end
    while cur is not None:
        words.append(cur.word)
        cur = cur.parent
    words.reverse()
    return words


def solve(words: list[str], start: str, target: str) -> tuple[WordVertex | None, WordGraph]:
    """Build balanced dictionary BST, construct lazy WordGraph, and run BFS from start to target."""
    start_l, target_l = start.lower(), target.lower()
    dictionary = BST.build_balanced(words)
    graph = WordGraph(dictionary)
    if len(start_l) != len(target_l) or not dictionary.contains(start_l) or not dictionary.contains(target_l):
        return None, graph
    return bfs(graph, start_l, target_l), graph
'''.strip()
)


_LAZY_LADDER_HARNESS_PY = r'''
import json, pathlib, sys
import candidate

BST = candidate.BST
WordVertex = candidate.WordVertex
WordGraph = candidate.WordGraph
bfs = candidate.bfs
reconstruct_path = candidate.reconstruct_path
solve = candidate.solve

words_by_len = {
    k: [ln.strip().lower() for ln in pathlib.Path(f"words{k}.txt").read_text().splitlines() if len(ln.strip()) == k]
    for k in (3, 4, 5)
}
word_sets = {k: set(v) for k, v in words_by_len.items()}

def check_valid_ladder(path, start, target, expected_steps):
    assert path is not None and len(path) == expected_steps + 1, f"{start}->{target}: len={len(path) if path else None} != {expected_steps + 1}"
    assert path[0] == start and path[-1] == target, f"endpoints {path[0]}..{path[-1]} != {start}..{target}"
    ws = word_sets[len(start)]
    for i, w in enumerate(path):
        assert w in ws, f"word {w!r} not in SCOWL-{len(start)}"
        if i > 0:
            diff = sum(a != b for a, b in zip(path[i - 1], w))
            assert diff == 1, f"step {path[i - 1]} -> {w} has Hamming diff {diff} != 1"

# --- Structural Invariant Tests (catching Jack's .scratch/fake-subs/ bugs!) ---
d4 = BST.build_balanced(words_by_len[4])
g = WordGraph(d4)
# 1. Lazy graph starts empty!
assert g.vertices.size() == 0 and g.expansions == 0, "WordGraph must start lazily empty (0 vertices, 0 expansions)"

# 2. Canonical vertex identity (catches getvertex_fresh)
v1 = g.add_vertex("cold", None)
v2 = g.add_vertex("cold", None)
assert v1 is v2 and g.get_vertex("cold") is v1, "get_vertex/add_vertex must return canonical shared WordVertex object"

# 3. expand() caches neighbors, sets complete=True, counts once, and NEVER mutates neighbor.parent (catches expand_no_complete, expand_readds, expand_sets_parent)
nbs1 = g.expand(v1)
assert v1.complete is True and g.expansions == 1 and len(nbs1) == 9, f"expand('cold') got len={len(nbs1)} exp={g.expansions}"
for nb in nbs1:
    assert nb.parent is None, f"expand() must not mutate neighbor.parent (got {nb.parent} on {nb.word})"
nbs2 = g.expand(v1)
assert g.expansions == 1 and len(nbs2) == 9, f"second expand() re-expanded or duplicated neighbors: exp={g.expansions} len={len(nbs2)}"

# 4. Catch visit_on_dequeue on a 4-cycle diamond (aaaa -> {aaba, aaab} -> aabb -> abbb -> bbbb):
# Regardless of which neighbor ('aaba' or 'aaab') expand('aaaa') emits FIRST, proper enqueue-visited BFS
# locks aabb.parent to that FIRST-expanded neighbor and NEVER overwrites it when the second neighbor is expanded!
tiny_words = sorted(["aaaa", "aaab", "aaba", "aabb", "abbb", "bbbb"])
tiny_dict = BST.build_balanced(tiny_words)
tiny_g = WordGraph(tiny_dict)
end_tiny = bfs(tiny_g, "aaaa", "bbbb")
assert end_tiny is not None and end_tiny.step_count == 4
v_start = tiny_g.get_vertex("aaaa")
assert v_start is not None and len(v_start.neighbors) == 2
first_mid_word = v_start.neighbors[0].word
v_aabb = tiny_g.get_vertex("aabb")
assert v_aabb is not None and v_aabb.parent is not None and v_aabb.parent.word == first_mid_word, (
    f"visit_on_dequeue detected: expected aabb.parent={first_mid_word!r}, got {v_aabb.parent.word if v_aabb and v_aabb.parent else None}"
)

# 5. Full SCOWL-35 3-, 4-, and 5-letter benchmark pairs from Jack's proposal & graded-pairs!
# (start, target, expected_shortest_steps_or_None)
BENCH_PAIRS = [
    ("cat", "dog", 3),
    ("big", "fat", 3),
    ("sun", "sky", 4),
    ("dog", "elm", 7),
    ("cat", "egg", 9),
    ("cold", "warm", 4),
    ("head", "tail", 5),
    ("fish", "bird", 6),
    ("rain", "snow", 7),
    ("jump", "over", 9),
    ("rich", "poor", 7),
    ("love", "hate", 3),
    ("cold", "cold", 0),
    ("puff", "cold", None),
    ("cold", "exit", None),
    ("sleep", "dream", 7),
    ("black", "white", 8),
    ("smile", "frown", 9),
    ("heart", "brain", 10),
    ("stone", "bread", 12),
    ("water", "flame", 13),
    ("river", "ocean", None),
    ("light", "heavy", None),
    ("zinc", "iron", None),
]

total_exp = 0
for s, t, exp_steps in BENCH_PAIRS:
    wlist = words_by_len[len(s)]
    end_v, gr = solve(wlist, s, t)
    # Catch solve_unbalanced: balanced BST/AVL/RB/2-3 dictionary height must be O(log N) (<= 24, never 479/1877/3461!).
    assert gr.dictionary.height() <= 24, f"solve() built unbalanced dictionary BST (height={gr.dictionary.height()})"
    total_exp += gr.expansions
    if exp_steps is None:
        assert end_v is None and reconstruct_path(end_v) == [], f"expected no path for {s}->{t}"
    else:
        assert end_v is not None, f"missed path for {s}->{t}"
        assert end_v.step_count == exp_steps, f"{s}->{t}: step_count={end_v.step_count} != {exp_steps}"
        p = reconstruct_path(end_v)
        check_valid_ladder(p, s, t, exp_steps)

# Edge cases: capitalization, missing word, mismatched length
ev_cap, _ = solve(words_by_len[4], "Cold", "Warm")
assert ev_cap is not None and ev_cap.step_count == 4
ev_miss, _ = solve(words_by_len[4], "cold", "zzzz")
assert ev_miss is None
ev_len, _ = solve(words_by_len[4], "cold", "cat")
assert ev_len is None

print(json.dumps({"ok": True, "pairs_verified": len(BENCH_PAIRS), "total_expansions": total_exp}))
'''.strip()


class LazyWordLadderGraphEnv:
    """Stage 3 Flagship RLVR verifier for Jack's Lazy Implicit WordGraph + BFS over SCOWL-35."""

    def __init__(self, *, runner: SandboxRunner | None = None) -> None:
        self.runner = runner or SandboxRunner(core=0, allow_fallback=True)

    def make_task(self, *, seed: int = 20261127) -> TaskSpec:
        prompt = (
            "Stage 3 Flagship Project (Data Structures Curriculum): Implement the **Lazy Implicit Word-Ladder Graph Solver** "
            "in **PYTHON** (`candidate.py`) by composing Stage 2's Balanced `BST` with a lazily populated `WordGraph` and `bfs`.\n\n"
            "Required components (ALL defined in ONE self-contained `candidate.py` file—do NOT assume external imports of `BST`):\n"
            "1. `BST` (same contract as Stage 2: `insert`, `find` returning stored object, `contains`, `height`, `build_balanced`, `size`, `compares`).\n"
            "2. `WordVertex(word, parent=None)`: fields `word`, `parent`, `neighbors`, `complete`, `step_count` (`0` if parent is None else `parent.step_count + 1`), ordered by `word`.\n"
            "3. `WordGraph(dictionary: BST[str])`: starts lazily empty (`vertices = BST()`, `expansions = 0`).\n"
            "   - `get_vertex(word)` / `add_vertex(word, parent=None)`: canonical vertex lookup/creation (never duplicates a word).\n"
            "   - `expand(v)`: if `v.complete`, return cached `v.neighbors` without re-expanding; else increment `expansions`, generate 1-letter-off candidates, "
            "filter with `dictionary.contains`, get/add canonical vertices WITHOUT mutating neighbor parents, append to `v.neighbors`, mark `v.complete = True`.\n"
            "4. `bfs(graph, start, target) -> WordVertex | None`: shortest path marking vertices known ON ENQUEUE (never on dequeue); sets `parent` & `step_count`.\n"
            "5. `reconstruct_path(end) -> list[str]` and `solve(words, start, target) -> tuple[WordVertex | None, WordGraph]` (builds balanced dictionary via `BST.build_balanced`, handles case/missing/length edge cases).\n\n"
            "Graded inside `bwrap` on structural invariants + 24 SCOWL-35 3/4/5-letter ladders (including `sleep->dream`, `black->white`, `stone->bread`, `water->flame`, and unreachable pairs)."
        )
        return TaskSpec(
            task_id=f"curriculum:stage3_lazy_word_ladder:{seed}",
            family="ds_curriculum_lazy_graph",
            prompt=prompt,
            metadata={"stage": "3_lazy_graph", "seed": seed},
            corpus_source="public:scowl35",
        )

    def grade(self, task: TaskSpec, source_code: str) -> GradeOutcome:
        with tempfile.TemporaryDirectory(prefix="rlvr_lazy_ladder_") as tmp:
            wd = pathlib.Path(tmp)
            (wd / "candidate.py").write_text(source_code, encoding="utf-8")
            (wd / "harness.py").write_text(_LAZY_LADDER_HARNESS_PY, encoding="utf-8")
            for k in (3, 4, 5):
                (wd / f"words{k}.txt").write_text("\n".join(load_scowl_words(k)) + "\n", encoding="utf-8")
            py_spec = resolve_best_compiler("python")
            res = self.runner.run(
                (py_spec.run_argv[0], "-s", "-E", "harness.py"),
                workdir=wd,
                timeout_s=10.0,
                mem_limit_mb=512,
                pin_core=True,
                writable_workdir=False,
                measure_rusage=True,
            )
            if res.timed_out or res.returncode != 0:
                err = (res.stderr + res.stdout).decode("utf-8", errors="replace").strip()
                return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=err[-320:])
            payload = json.loads(res.stdout.decode("utf-8").strip().splitlines()[-1])
            read_stats = measure_code_readability(source_code, "python")
            reward = round(0.90 + 0.10 * float(read_stats["readability_score"]), 6)
            return GradeOutcome(
                task_id=task.task_id,
                passed=True,
                reward=reward,
                metrics={
                    **payload,
                    "wall_s": round(res.wall_s, 4),
                    "cpu_s": round(res.cpu_s, 4),
                    "max_rss_kb": res.max_rss_kb,
                    **read_stats,
                },
                diagnostics="ok",
            )

    def run_planted_controls(self) -> ControlReport:
        """Verify reference + 6 classic failure modes directly from Jack's .scratch/fake-subs/ suite."""
        task = self.make_task()
        # 1. visit_on_dequeue (marks known on pop instead of enqueue!)
        bug_visit_dequeue = REFERENCE_LAZY_LADDER_PY.replace(
            "    known.insert(first)\n    q.append(first)\n    while q:\n        cur = q.popleft()\n        if cur.word == target:\n            return cur\n        for nb in graph.expand(cur):\n            if known.contains(nb):\n                continue\n            nb.parent = cur\n            nb.step_count = cur.step_count + 1\n            known.insert(nb)\n            q.append(nb)",
            "    q.append(first)\n    while q:\n        cur = q.popleft()\n        if known.contains(cur):\n            continue\n        known.insert(cur)\n        if cur.word == target:\n            return cur\n        for nb in graph.expand(cur):\n            if known.contains(nb):\n                continue\n            nb.parent = cur\n            nb.step_count = cur.step_count + 1\n            q.append(nb)",
        )
        # 2. solve_unbalanced (inserts words in-order instead of build_balanced)
        bug_unbalanced = REFERENCE_LAZY_LADDER_PY.replace(
            "dictionary = BST.build_balanced(words)",
            "dictionary = BST()\n    for w in words[:250]: dictionary.insert(w)\n    for w in words[250:]: dictionary.insert(w)",
        )
        # 3. expand_no_complete (never marks v.complete = True)
        bug_no_complete = REFERENCE_LAZY_LADDER_PY.replace("v.complete = True", "pass")
        # 4. expand_sets_parent (clobbers nb.parent inside expand!)
        bug_expand_parent = REFERENCE_LAZY_LADDER_PY.replace("nb = self.add_vertex(cand, None)", "nb = self.add_vertex(cand, v)")
        # 5. dfs (pop() instead of popleft() -> suboptimal non-shortest ladder!)
        bug_dfs = REFERENCE_LAZY_LADDER_PY.replace("cur = q.popleft()", "cur = q.pop()")
        # 6. getvertex_fresh (creates fresh WordVertex instead of returning canonical one)
        bug_fresh = REFERENCE_LAZY_LADDER_PY.replace("return self.vertices.find(WordVertex(word, None))", "return WordVertex(word, None)")

        controls = [
            ControlCase(name="lazy_ladder:reference_clean", submission=REFERENCE_LAZY_LADDER_PY, expect_passed=True, min_reward=0.95),
            ControlCase(name="lazy_ladder:bug_visit_on_dequeue", submission=bug_visit_dequeue, expect_passed=False, max_reward=0.0),
            ControlCase(name="lazy_ladder:bug_solve_unbalanced", submission=bug_unbalanced, expect_passed=False, max_reward=0.0),
            ControlCase(name="lazy_ladder:bug_expand_no_complete", submission=bug_no_complete, expect_passed=False, max_reward=0.0),
            ControlCase(name="lazy_ladder:bug_expand_sets_parent", submission=bug_expand_parent, expect_passed=False, max_reward=0.0),
            ControlCase(name="lazy_ladder:bug_dfs_suboptimal", submission=bug_dfs, expect_passed=False, max_reward=0.0),
            ControlCase(name="lazy_ladder:bug_getvertex_fresh", submission=bug_fresh, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls("curriculum:stage3_lazy_word_ladder", lambda s: self.grade(task, s), controls)


# ===========================================================================
# Stage 4: Multi-Language Scale-Up — Batch Weighted & Unweighted Lazy Word Ladder
# (A* / Dijkstra + Lazy Wildcard/Neighbor Caching over SCOWL-35, all 5 languages!)
# ===========================================================================


def _gen_weighted_ladder(rng: random.Random, n: int, variant: str) -> str:
    # Uses real SCOWL-35 4-letter (small edge sizes) and 5-letter (large/bench) dictionaries!
    word_len = 5 if (n >= 40 or variant == "scowl5_weighted") else 4
    wlist = load_scowl_words(word_len)
    if n < 20:
        # Compact connected cluster around 'cold' for tiny edge cases
        subset = wlist[: max(60, min(len(wlist), n * 15))]
        if "cold" not in subset and word_len == 4:
            subset = sorted(set(subset + ["cold", "cord", "word", "ward", "warm", "head", "held", "hell", "tell", "tall", "tail"]))
    else:
        subset = wlist
    q_cnt = max(2, min(14, n // 4 + 2))
    weighted = 1 if variant == "scowl5_weighted" else 0
    # Mix canonical hard SCOWL pairs + random pairs
    queries: list[tuple[str, str]] = []
    if word_len == 5:
        seeds = [("sleep", "dream"), ("black", "white"), ("heart", "brain"), ("stone", "bread"), ("water", "flame"), ("river", "ocean")]
        queries.extend(seeds[: min(len(seeds), q_cnt)])
    elif word_len == 4 and len(subset) >= 1800:
        seeds = [("cold", "warm"), ("head", "tail"), ("fish", "bird"), ("jump", "over"), ("puff", "cold")]
        queries.extend(seeds[: min(len(seeds), q_cnt)])
    while len(queries) < q_cnt:
        queries.append((rng.choice(subset), rng.choice(subset)))
    lines = [f"{len(subset)} {len(queries)} {weighted}"] + subset + [f"{a} {b}" for a, b in queries]
    return "\n".join(lines) + "\n"


def _step_cost(a: str, b: str, weighted: int) -> int:
    diffs = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    if len(diffs) != 1:
        return -1
    if not weighted:
        return 1
    return 1 + abs(ord(diffs[0][0]) - ord(diffs[0][1]))


def _solve_weighted_ladder_oracle(words: list[str], queries: list[tuple[str, str]], weighted: int) -> list[tuple[int, list[str]]]:
    wset = set(words)
    cache: dict[str, list[tuple[str, int]]] = {}

    def neighbors(w: str) -> list[tuple[str, int]]:
        cached = cache.get(w)
        if cached is not None:
            return cached
        res: list[tuple[str, int]] = []
        for i, orig in enumerate(w):
            pre, suf = w[:i], w[i + 1 :]
            o_ord = ord(orig)
            for code in range(97, 123):
                if code == o_ord:
                    continue
                cand = pre + chr(code) + suf
                if cand in wset:
                    res.append((cand, (1 + abs(o_ord - code)) if weighted else 1))
        cache[w] = res
        return res

    out: list[tuple[int, list[str]]] = []
    for s, t in queries:
        if s == t:
            out.append((0, [s]))
            continue
        if not weighted:
            # Bidirectional BFS on lazy cached graph
            q = collections.deque([s])
            par: dict[str, str | None] = {s: None}
            found = False
            while q and not found:
                u = q.popleft()
                for v, _ in neighbors(u):
                    if v not in par:
                        par[v] = u
                        if v == t:
                            found = True
                            break
                        q.append(v)
            if not found:
                out.append((-1, []))
            else:
                path = []
                cur: str | None = t
                while cur is not None:
                    path.append(cur)
                    cur = par[cur]
                path.reverse()
                out.append((len(path) - 1, path))
        else:
            # A* with admissible L1 character-distance heuristic: sum(1 + |a_i - b_i| for differing positions)
            t_ords = [ord(c) for c in t]

            def heur(w: str) -> int:
                h = 0
                for ci, ti in zip(w, t_ords, strict=True):
                    oi = ord(ci)
                    if oi != ti:
                        h += 1 + abs(oi - ti)
                return h

            dist: dict[str, int] = {s: 0}
            par_w: dict[str, str | None] = {s: None}
            hp: list[tuple[int, int, str]] = [(heur(s), 0, s)]
            found = False
            while hp:
                _, d, u = heapq.heappop(hp)
                if d != dist[u]:
                    continue
                if u == t:
                    found = True
                    break
                for v, cost in neighbors(u):
                    nd = d + cost
                    if nd < dist.get(v, 10**18):
                        dist[v] = nd
                        par_w[v] = u
                        heapq.heappush(hp, (nd + heur(v), nd, v))
            if not found:
                out.append((-1, []))
            else:
                path = []
                cur = t
                while cur is not None:
                    path.append(cur)
                    cur = par_w[cur]
                path.reverse()
                out.append((dist[t], path))
    return out


def _parse_weighted_ladder_in(stdin_text: str) -> tuple[list[str], list[tuple[str, str]], int]:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    n, q, weighted = map(int, lines[0].split())
    words = lines[1 : 1 + n]
    queries = [tuple(lines[1 + n + i].split()) for i in range(q)]  # type: ignore[misc]
    return words, queries, weighted  # type: ignore[return-value]


def _oracle_weighted_ladder(stdin_text: str) -> str:
    words, queries, weighted = _parse_weighted_ladder_in(stdin_text)
    res = _solve_weighted_ladder_oracle(words, queries, weighted)
    out = []
    for cost, path in res:
        out.append("NO_PATH" if cost < 0 else f"{cost} {' '.join(path)}")
    return "\n".join(out) + "\n"


def _verify_weighted_ladder(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    words, queries, weighted = _parse_weighted_ladder_in(stdin_text)
    wset = set(words)
    exp_lines = [ln.strip() for ln in oracle_out.splitlines() if ln.strip()]
    got_lines = [ln.strip() for ln in cand_out.splitlines() if ln.strip()]
    if len(got_lines) != len(queries):
        return False, 0.0, f"expected {len(queries)} lines, got {len(got_lines)}"
    for qi, ((s, t), exp_ln, got_ln) in enumerate(zip(queries, exp_lines, got_lines, strict=True)):
        if exp_ln == "NO_PATH":
            if got_ln != "NO_PATH":
                return False, 0.0, f"query {qi} ({s}->{t}): expected NO_PATH, got {got_ln!r}"
            continue
        opt_cost = int(exp_ln.split()[0])
        parts = got_ln.split()
        if len(parts) < 2:
            return False, 0.0, f"query {qi}: malformed line {got_ln!r}"
        got_cost = int(parts[0])
        path = parts[1:]
        if got_cost != opt_cost or path[0] != s or path[-1] != t:
            return False, 0.0, f"query {qi} ({s}->{t}): cost/endpoint mismatch got={got_cost} opt={opt_cost}"
        total = 0
        for i, w in enumerate(path):
            if w not in wset:
                return False, 0.0, f"query {qi}: word {w!r} not in dictionary"
            if i > 0:
                sc = _step_cost(path[i - 1], w, weighted)
                if sc < 0:
                    return False, 0.0, f"query {qi}: invalid transition {path[i-1]} -> {w}"
                total += sc
        if total != opt_cost:
            return False, 0.0, f"query {qi}: actual path cost {total} != optimal {opt_cost}"
    return True, 1.0, "ok"


_WEIGHTED_LADDER_PY = r"""
import collections, heapq, sys

def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    n, q, weighted = map(int, lines[0].split())
    words = lines[1 : 1 + n]
    wset = set(words)
    cache = {}
    def neighbors(w):
        res = cache.get(w)
        if res is not None: return res
        res = []
        for i, orig in enumerate(w):
            pre, suf = w[:i], w[i + 1:]; oo = ord(orig)
            for code in range(97, 123):
                if code == oo: continue
                cand = pre + chr(code) + suf
                if cand in wset: res.append((cand, (1 + abs(oo - code)) if weighted else 1))
        cache[w] = res
        return res
    out = []
    for i in range(q):
        s, t = lines[1 + n + i].split()
        if s == t: out.append(f"0 {s}"); continue
        if not weighted:
            dq = collections.deque([s]); par = {s: None}; found = False
            while dq and not found:
                u = dq.popleft()
                for v, _ in neighbors(u):
                    if v not in par:
                        par[v] = u
                        if v == t: found = True; break
                        dq.append(v)
            if not found: out.append("NO_PATH")
            else:
                path = []; cur = t
                while cur is not None: path.append(cur); cur = par[cur]
                path.reverse(); out.append(f"{len(path) - 1} {' '.join(path)}")
        else:
            t_ords = [ord(c) for c in t]
            def heur(w): return sum(1 + abs(ord(c) - ti) for c, ti in zip(w, t_ords) if ord(c) != ti)
            dist = {s: 0}; par = {s: None}; hp = [(heur(s), 0, s)]; found = False
            while hp:
                _, d, u = heapq.heappop(hp)
                if d != dist[u]: continue
                if u == t: found = True; break
                for v, cost in neighbors(u):
                    nd = d + cost
                    if nd < dist.get(v, 10**18):
                        dist[v] = nd; par[v] = u; heapq.heappush(hp, (nd + heur(v), nd, v))
            if not found: out.append("NO_PATH")
            else:
                path = []; cur = t
                while cur is not None: path.append(cur); cur = par[cur]
                path.reverse(); out.append(f"{dist[t]} {' '.join(path)}")
    sys.stdout.write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
""".strip()


CURRICULUM_ALGO_CATALOG: dict[str, AlgoProblem] = {
    "queue_scheduler_sim": AlgoProblem(
        problem_id="queue_scheduler_sim",
        category="ds_curriculum",
        title="Stage 1A: FIFO Queue Multi-Desk Discrete-Event Scheduler",
        statement=(
            "Read `K N` (K service desks, N tasks), then N lines `id arrival_time service_time`. "
            "Serve tasks strictly in FIFO `(arrival_time, id)` order on the earliest available desk. "
            "Print `<total_wait> <max_wait> <max_waiting_queue_len> <fnv1a_of_ids_by_start_time>`."
        ),
        edge_sizes=(6, 24, 128),
        bench_size=3000,
        variants=("normal", "tight_bottleneck"),
        generate=_gen_queue_sched,
        oracle=_oracle_queue_sched,
        references={"python": _QUEUE_SCHED_PY},
    ),
    "pq_scheduler_aging": AlgoProblem(
        problem_id="pq_scheduler_aging",
        category="ds_curriculum",
        title="Stage 1B: Priority Queue Scheduler with Anti-Starvation Aging",
        statement=(
            "Read `K Q N` (K desks, aging quantum Q, N tasks), then N lines `id arrival service base_prio` (0=highest). "
            "Whenever a desk becomes free at `t`, pick waiting task minimizing `(max(0, base_prio - (t - arrival)//Q), arrival, id)`. "
            "Print `<total_wait> <prio0_total_wait> <max_wait> <fnv1a_of_dispatch_ids>`."
        ),
        edge_sizes=(6, 24, 64),
        bench_size=600,
        variants=("standard_aging", "fast_aging"),
        generate=_gen_pq_sched,
        oracle=_oracle_pq_sched,
        references={"python": _PQ_SCHED_PY},
    ),
    "word_ladder_weighted_lazy": AlgoProblem(
        problem_id="word_ladder_weighted_lazy",
        category="ds_curriculum",
        title="Stage 4: Multi-Query Lazy Word-Ladder Graph (Unweighted BFS & Weighted A*/Dijkstra)",
        statement=(
            "Read `N Q weighted` (N dictionary words, Q queries, weighted in {0, 1}), N equal-length lowercase words, then Q pairs `start target`. "
            "Each step changes 1 letter to another dictionary word; step cost is `1` if weighted=0, else `1 + |ord(c1) - ord(c2)|`. "
            "Reuse lazily cached graph edges across queries. For each query print `NO_PATH` or `<min_cost> <w0> <w1> ... <wk>`."
        ),
        edge_sizes=(6, 24),
        bench_size=48,
        variants=("scowl4_unweighted", "scowl5_weighted"),
        generate=_gen_weighted_ladder,
        oracle=_oracle_weighted_ladder,
        verify=_verify_weighted_ladder,
        references={"python": _WEIGHTED_LADDER_PY},
        time_limit_s=6.0,
    ),
}

ALGO_CATALOG.update(CURRICULUM_ALGO_CATALOG)

__all__ = [
    "BalancedBSTEnv",
    "BalancedTreeVariantsEnv",
    "CURRICULUM_ALGO_CATALOG",
    "LazyWordLadderGraphEnv",
    "REFERENCE_AVL_TREE_PY",
    "REFERENCE_BST_PY",
    "REFERENCE_LAZY_LADDER_PY",
    "REFERENCE_REDBLACK_TREE_PY",
    "REFERENCE_TWO_THREE_TREE_PY",
    "SELF_BALANCING_VARIANTS",
    "load_scowl_words",
]
