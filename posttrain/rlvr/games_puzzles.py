"""Verified Game & Puzzle Solvers + Adversarial Bot Arenas across C, C++, Python, Rust, and Go.

Provides:
1. Eight property-verified combinatorial puzzle & search ``AlgoProblem`` families (registerable
   directly into ``ALGO_CATALOG`` and graded in ``MultiLangAlgoBenchEnv``):
   - ``sudoku_dlx``: 9x9 Sudoku solver (Exact Cover / Dancing Links / MRV bitmask search)
   - ``n_queens_exact``: Large N-Queens solver (O(N) constructive / min-conflicts / bitmask DFS)
   - ``sat_cdcl``: DIMACS 3-SAT / CNF Boolean satisfiability solver (DPLL + unit propagation / CDCL)
   - ``sliding_puzzle_astar``: 8-Puzzle & 15-Puzzle optimal shortest-path solver (A* / IDA*)
   - ``sokoban_planner``: Sokoban shortest-step box-pushing planner (BFS / A* + deadlock pruning)
   - ``rush_hour_bfs``: Rush Hour 6x6 traffic-jam optimal slide solver (state-space BFS)
   - ``graph_coloring_exact``: Exact minimum graph coloring / chromatic number (DSATUR + B&B)
   - ``nim_sprague_grundy``: Multi-heap impartial subtraction games (Sprague-Grundy mex + winning move)
2. Two persistent-sandbox adversarial game-bot arenas (``bwrap`` line-protocol, zero spawn storm):
   - ``Connect4ArenaEnv``: 6x7 Connect-4 tactical suite + paired matches vs L1 tactical & L2 4-ply Alpha-Beta
   - ``OthelloArenaEnv``: 8x8 Othello/Reversi paired matches vs L1 greedy & L2 positional Alpha-Beta
"""

from __future__ import annotations

import collections
import dataclasses
import os
import pathlib
import random
import select
import subprocess
import tempfile
import time
from typing import Any

from .algos_multilang import (
    ALGO_CATALOG,
    AlgoProblem,
    CompilerSpec,
    _clean_display_cmd,
    measure_code_readability,
    resolve_best_compiler,
)
from .common import ControlCase, ControlReport, GradeOutcome, SandboxRunner, TaskSpec, verify_controls

# ===========================================================================
# 1. Sudoku Solver (9x9 Exact Cover / MRV Bitmask)
# ===========================================================================


def _sudoku_count_solutions(grid: list[int], limit: int = 2) -> int:
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    empties: list[int] = []
    for idx, v in enumerate(grid):
        r, c = divmod(idx, 9)
        b = (r // 3) * 3 + (c // 3)
        if v:
            bit = 1 << v
            if (rows[r] | cols[c] | boxes[b]) & bit:
                return 0
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
        else:
            empties.append(idx)

    full = 0x3FE  # bits 1..9
    found = 0

    def dfs(pos: int) -> None:
        nonlocal found
        if found >= limit:
            return
        if pos == len(empties):
            found += 1
            return
        best_i = pos
        best_cnt = 10
        best_mask = 0
        for i in range(pos, len(empties)):
            cell = empties[i]
            r, c = divmod(cell, 9)
            b = (r // 3) * 3 + (c // 3)
            avail = full & ~(rows[r] | cols[c] | boxes[b])
            cnt = avail.bit_count()
            if cnt == 0:
                return
            if cnt < best_cnt:
                best_cnt = cnt
                best_i = i
                best_mask = avail
                if cnt == 1:
                    break
        empties[pos], empties[best_i] = empties[best_i], empties[pos]
        cell = empties[pos]
        r, c = divmod(cell, 9)
        b = (r // 3) * 3 + (c // 3)
        mask = best_mask
        while mask and found < limit:
            bit = mask & -mask
            mask ^= bit
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            dfs(pos + 1)
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
        empties[pos], empties[best_i] = empties[best_i], empties[pos]

    dfs(0)
    return found


def _sudoku_solve_one(grid: list[int]) -> list[int] | None:
    arr = list(grid)
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    empties: list[int] = []
    for idx, v in enumerate(arr):
        r, c = divmod(idx, 9)
        b = (r // 3) * 3 + (c // 3)
        if v:
            bit = 1 << v
            if (rows[r] | cols[c] | boxes[b]) & bit:
                return None
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
        else:
            empties.append(idx)
    full = 0x3FE

    def dfs(pos: int) -> bool:
        if pos == len(empties):
            return True
        best_i = pos
        best_cnt = 10
        best_mask = 0
        for i in range(pos, len(empties)):
            cell = empties[i]
            r, c = divmod(cell, 9)
            b = (r // 3) * 3 + (c // 3)
            avail = full & ~(rows[r] | cols[c] | boxes[b])
            cnt = avail.bit_count()
            if cnt == 0:
                return False
            if cnt < best_cnt:
                best_cnt = cnt
                best_i = i
                best_mask = avail
                if cnt == 1:
                    break
        empties[pos], empties[best_i] = empties[best_i], empties[pos]
        cell = empties[pos]
        r, c = divmod(cell, 9)
        b = (r // 3) * 3 + (c // 3)
        mask = best_mask
        while mask:
            bit = mask & -mask
            mask ^= bit
            val = bit.bit_length() - 1
            arr[cell] = val
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            if dfs(pos + 1):
                return True
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
            arr[cell] = 0
        empties[pos], empties[best_i] = empties[best_i], empties[pos]
        return False

    return arr if dfs(0) else None


def _gen_sudoku(rng: random.Random, n: int, variant: str) -> str:
    t_cnt = max(1, min(12, n))
    holes_target = {"standard": 40, "hard_minimal": 48, "diagonal_heavy": 44}.get(variant, 42)
    out = [str(t_cnt)]
    for _ in range(t_cnt):
        digits = list(range(1, 10))
        rng.shuffle(digits)
        row_bands = [0, 1, 2]
        col_stacks = [0, 1, 2]
        rng.shuffle(row_bands)
        rng.shuffle(col_stacks)
        row_order: list[int] = []
        for b in row_bands:
            sub = [b * 3, b * 3 + 1, b * 3 + 2]
            rng.shuffle(sub)
            row_order.extend(sub)
        col_order: list[int] = []
        for s in col_stacks:
            sub = [s * 3, s * 3 + 1, s * 3 + 2]
            rng.shuffle(sub)
            col_order.extend(sub)
        transpose = rng.random() < 0.5
        grid = [0] * 81
        for r in range(9):
            for c in range(9):
                rr, cc = (c, r) if transpose else (r, c)
                v = digits[(row_order[rr] * 3 + row_order[rr] // 3 + col_order[cc]) % 9]
                grid[r * 9 + c] = v

        cells = list(range(81))
        if variant == "diagonal_heavy":
            cells.sort(key=lambda idx: (abs(idx // 9 - idx % 9), rng.random()))
        else:
            rng.shuffle(cells)
        removed = 0
        for idx in cells:
            if removed >= holes_target:
                break
            saved = grid[idx]
            grid[idx] = 0
            if _sudoku_count_solutions(grid, limit=2) == 1:
                removed += 1
            else:
                grid[idx] = saved
        for r in range(9):
            out.append("".join(str(grid[r * 9 + c]) for c in range(9)))
    return "\n".join(out) + "\n"


def _oracle_sudoku(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    t_cnt = int(lines[0])
    out: list[str] = []
    pos = 1
    for _ in range(t_cnt):
        grid = [int(ch) for r in range(9) for ch in lines[pos + r]]
        pos += 9
        sol = _sudoku_solve_one(grid)
        if sol is None:
            raise ValueError("Generated unsolvable Sudoku")
        for r in range(9):
            out.append("".join(str(sol[r * 9 + c]) for c in range(9)))
    return "\n".join(out) + "\n"


def _verify_sudoku(stdin_text: str, cand_out: str, _oracle_out: str) -> tuple[bool, float, str]:
    in_lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    t_cnt = int(in_lines[0])
    out_lines = [ln.strip() for ln in cand_out.splitlines() if ln.strip()]
    if len(out_lines) != t_cnt * 9:
        return False, 0.0, f"expected {t_cnt * 9} grid rows, got {len(out_lines)}"
    valid_digits = set("123456789")
    for k in range(t_cnt):
        clue_rows = in_lines[1 + 9 * k : 1 + 9 * (k + 1)]
        sol_rows = out_lines[9 * k : 9 * (k + 1)]
        for r in range(9):
            if len(sol_rows[r]) != 9 or set(sol_rows[r]) != valid_digits:
                return False, 0.0, f"puzzle {k} row {r} invalid: {sol_rows[r]!r}"
            for c in range(9):
                if clue_rows[r][c] != "0" and sol_rows[r][c] != clue_rows[r][c]:
                    return False, 0.0, f"puzzle {k} clue overwritten at ({r},{c})"
        for c in range(9):
            if {sol_rows[r][c] for r in range(9)} != valid_digits:
                return False, 0.0, f"puzzle {k} col {c} invalid"
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                box = {sol_rows[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3)}
                if box != valid_digits:
                    return False, 0.0, f"puzzle {k} box ({br},{bc}) invalid"
    return True, 1.0, "ok"


_SUDOKU_PY = r"""
import sys

FULL = 0x3FE

def solve(grid):
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    empties = []
    for idx, v in enumerate(grid):
        r, c = divmod(idx, 9)
        b = (r // 3) * 3 + (c // 3)
        if v:
            bit = 1 << v
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
        else:
            empties.append(idx)

    def dfs(pos):
        if pos == len(empties):
            return True
        best_i = pos
        best_cnt = 10
        best_mask = 0
        for i in range(pos, len(empties)):
            cell = empties[i]
            r, c = divmod(cell, 9)
            b = (r // 3) * 3 + (c // 3)
            avail = FULL & ~(rows[r] | cols[c] | boxes[b])
            cnt = avail.bit_count()
            if cnt == 0:
                return False
            if cnt < best_cnt:
                best_cnt = cnt
                best_i = i
                best_mask = avail
                if cnt == 1:
                    break
        empties[pos], empties[best_i] = empties[best_i], empties[pos]
        cell = empties[pos]
        r, c = divmod(cell, 9)
        b = (r // 3) * 3 + (c // 3)
        mask = best_mask
        while mask:
            bit = mask & -mask
            mask ^= bit
            grid[cell] = bit.bit_length() - 1
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            if dfs(pos + 1):
                return True
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
            grid[cell] = 0
        empties[pos], empties[best_i] = empties[best_i], empties[pos]
        return False

    dfs(0)
    return grid

def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    t_cnt = int(lines[0])
    out = []
    pos = 1
    for _ in range(t_cnt):
        grid = [int(ch) for r in range(9) for ch in lines[pos + r]]
        pos += 9
        sol = solve(grid)
        for r in range(9):
            out.append("".join(str(sol[r * 9 + c]) for c in range(9)))
    sys.stdout.write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# 2. Large N-Queens Exact Solver (Constructive / Min-Conflicts / Backtracking)
# ===========================================================================


def _gen_n_queens(rng: random.Random, n: int, variant: str) -> str:
    base = max(4, n)
    if variant == "mod6_eq2":
        while base % 6 != 2 or base < 8:
            base += 1
    elif variant == "mod6_eq3":
        while base % 6 != 3 or base < 9:
            base += 1
    elif variant == "general":
        base = max(4, base + rng.randrange(0, 5))
    return f"{base}\n"


def _constructive_n_queens(n: int) -> list[int]:
    evens = list(range(2, n + 1, 2))
    odds = list(range(1, n + 1, 2))
    rem = n % 6
    if rem == 2:
        odds[0], odds[1] = odds[1], odds[0]  # 3, 1, 5, 7, ...
        odds.remove(5)
        odds.append(5)
        seq = evens + odds
    elif rem == 3:
        evens = evens[1:] + [2]
        odds = odds[2:] + [1, 3]
        seq = evens + odds
    else:
        seq = evens + odds
    return [x - 1 for x in seq]


def _oracle_n_queens(stdin_text: str) -> str:
    n = int(stdin_text.strip())
    return " ".join(str(c) for c in _constructive_n_queens(n)) + "\n"


def _verify_n_queens(stdin_text: str, cand_out: str, _oracle_out: str) -> tuple[bool, float, str]:
    n = int(stdin_text.strip())
    toks = cand_out.split()
    if len(toks) != n:
        return False, 0.0, f"expected {n} column indices, got {len(toks)}"
    try:
        cols = [int(t) for t in toks]
    except ValueError:
        return False, 0.0, "non-integer column index"
    seen_c: set[int] = set()
    seen_d1: set[int] = set()
    seen_d2: set[int] = set()
    for r, c in enumerate(cols):
        if c < 0 or c >= n:
            return False, 0.0, f"column {c} out of range [0, {n - 1}]"
        if c in seen_c or (r - c) in seen_d1 or (r + c) in seen_d2:
            return False, 0.0, f"queen conflict at row {r}, col {c}"
        seen_c.add(c)
        seen_d1.add(r - c)
        seen_d2.add(r + c)
    return True, 1.0, "ok"


_N_QUEENS_PY = r"""
import sys

def solve_n_queens(n: int) -> list[int]:
    evens = list(range(2, n + 1, 2))
    odds = list(range(1, n + 1, 2))
    rem = n % 6
    if rem == 2:
        odds[0], odds[1] = odds[1], odds[0]
        odds.remove(5)
        odds.append(5)
        seq = evens + odds
    elif rem == 3:
        evens = evens[1:] + [2]
        odds = odds[2:] + [1, 3]
        seq = evens + odds
    else:
        seq = evens + odds
    return [x - 1 for x in seq]

def main() -> None:
    n = int(sys.stdin.read().strip())
    cols = solve_n_queens(n)
    sys.stdout.write(" ".join(map(str, cols)) + "\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# 3. 3-SAT / CNF Boolean Satisfiability Solver (DPLL / CDCL)
# ===========================================================================


def _dpll_solve(num_vars: int, clauses: list[tuple[int, ...]]) -> list[int] | None:
    assign: list[int] = [0] * (num_vars + 1)  # 0 unassigned, 1 True, -1 False

    def rec(cl_list: list[tuple[int, ...]], trail: list[int]) -> bool:
        while True:
            unit_lit = 0
            new_cl: list[tuple[int, ...]] = []
            for cl in cl_list:
                sat = False
                rem: list[int] = []
                for lit in cl:
                    v = assign[abs(lit)]
                    if (v == 1 and lit > 0) or (v == -1 and lit < 0):
                        sat = True
                        break
                    if v == 0:
                        rem.append(lit)
                if sat:
                    continue
                if not rem:
                    return False
                if len(rem) == 1:
                    unit_lit = rem[0]
                new_cl.append(tuple(rem))
            cl_list = new_cl
            if not cl_list:
                return True
            if unit_lit != 0:
                var = abs(unit_lit)
                val = 1 if unit_lit > 0 else -1
                if assign[var] == -val:
                    return False
                if assign[var] == 0:
                    assign[var] = val
                    trail.append(var)
                continue
            break

        # Pick variable from shortest unresolved clause.
        shortest = min(cl_list, key=len)
        lit = shortest[0]
        var = abs(lit)
        for val in (1 if lit > 0 else -1, -1 if lit > 0 else 1):
            snap = len(trail)
            assign[var] = val
            trail.append(var)
            if rec(cl_list, trail):
                return True
            while len(trail) > snap:
                assign[trail.pop()] = 0
        return False

    if not rec(clauses, []):
        return None
    return [1 if assign[i] == 1 else 0 for i in range(1, num_vars + 1)]


def _gen_sat_cdcl(rng: random.Random, n: int, variant: str) -> str:
    if variant == "pigeonhole_unsat":
        holes = max(2, min(4, 2 + n // 10))
        pigeons = holes + 1
        num_vars = pigeons * holes
        clauses: list[list[int]] = []
        # Each pigeon in at least one hole
        for p in range(pigeons):
            clauses.append([p * holes + h + 1 for h in range(holes)])
        # No two pigeons in same hole
        for h in range(holes):
            for p1 in range(pigeons):
                for p2 in range(p1 + 1, pigeons):
                    clauses.append([-(p1 * holes + h + 1), -(p2 * holes + h + 1)])
    elif variant == "horn_chain":
        num_vars = max(4, min(32, n))
        clauses = [[1]]
        for i in range(1, num_vars):
            clauses.append([-i, i + 1])
        if rng.random() < 0.5:
            clauses.append([-num_vars])  # Contradiction -> UNSAT
        else:
            clauses.append([num_vars])
        for _ in range(num_vars):
            a, b = rng.sample(range(1, num_vars + 1), 2)
            clauses.append([-a, b])
    else:  # planted_sat
        num_vars = max(4, min(30, n))
        secret = [rng.choice((True, False)) for _ in range(num_vars + 1)]
        num_clauses = max(num_vars * 3, int(round(num_vars * 3.8)))
        clauses = []
        for _ in range(num_clauses):
            vs = rng.sample(range(1, num_vars + 1), min(3, num_vars))
            lits = [v if rng.random() < 0.5 else -v for v in vs]
            if not any((secret[abs(lit)] if lit > 0 else not secret[abs(lit)]) for lit in lits):
                idx = rng.randrange(len(lits))
                lits[idx] = -lits[idx]
            clauses.append(lits)
    lines = [f"{num_vars} {len(clauses)}"]
    for cl in clauses:
        lines.append(" ".join(str(x) for x in cl) + " 0")
    return "\n".join(lines) + "\n"


def _parse_cnf(stdin_text: str) -> tuple[int, list[tuple[int, ...]]]:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    num_vars, num_clauses = map(int, lines[0].split())
    clauses: list[tuple[int, ...]] = []
    for ln in lines[1 : 1 + num_clauses]:
        lits = [int(x) for x in ln.split() if int(x) != 0]
        clauses.append(tuple(lits))
    return num_vars, clauses


def _oracle_sat_cdcl(stdin_text: str) -> str:
    num_vars, clauses = _parse_cnf(stdin_text)
    sol = _dpll_solve(num_vars, clauses)
    if sol is None:
        return "UNSAT\n"
    return "SAT\n" + " ".join(str(b) for b in sol) + "\n"


def _verify_sat_cdcl(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    num_vars, clauses = _parse_cnf(stdin_text)
    toks = cand_out.split()
    if not toks:
        return False, 0.0, "empty output"
    oracle_is_unsat = oracle_out.strip().startswith("UNSAT")
    if toks[0] == "UNSAT":
        if len(toks) != 1:
            return False, 0.0, "unexpected output after UNSAT"
        if oracle_is_unsat:
            return True, 1.0, "ok"
        return False, 0.0, "reported UNSAT on satisfiable CNF"
    if toks[0] != "SAT":
        return False, 0.0, f"expected SAT or UNSAT, got {toks[0]!r}"
    if oracle_is_unsat:
        return False, 0.0, "reported SAT on UNSAT formula"
    if len(toks) != 1 + num_vars:
        return False, 0.0, f"expected {num_vars} truth values after SAT, got {len(toks) - 1}"
    vals = [0] * (num_vars + 1)
    for i in range(1, num_vars + 1):
        if toks[i] not in ("0", "1"):
            return False, 0.0, f"invalid truth value {toks[i]!r} for x_{i}"
        vals[i] = int(toks[i])
    for ci, cl in enumerate(clauses):
        if not any((vals[abs(lit)] == 1 if lit > 0 else vals[abs(lit)] == 0) for lit in cl):
            return False, 0.0, f"clause {ci} unsatisfied by assignment"
    return True, 1.0, "ok"


_SAT_CDCL_PY = r"""
import sys

def dpll(num_vars, clauses):
    assign = [0] * (num_vars + 1)

    def rec(cl_list, trail):
        while True:
            unit_lit = 0
            nxt = []
            for cl in cl_list:
                sat = False
                rem = []
                for lit in cl:
                    v = assign[abs(lit)]
                    if (v == 1 and lit > 0) or (v == -1 and lit < 0):
                        sat = True
                        break
                    if v == 0:
                        rem.append(lit)
                if sat:
                    continue
                if not rem:
                    return False
                if len(rem) == 1:
                    unit_lit = rem[0]
                nxt.append(tuple(rem))
            cl_list = nxt
            if not cl_list:
                return True
            if unit_lit:
                var = abs(unit_lit)
                val = 1 if unit_lit > 0 else -1
                if assign[var] == -val:
                    return False
                if assign[var] == 0:
                    assign[var] = val
                    trail.append(var)
                continue
            break

        shortest = min(cl_list, key=len)
        lit = shortest[0]
        var = abs(lit)
        for val in (1 if lit > 0 else -1, -1 if lit > 0 else 1):
            snap = len(trail)
            assign[var] = val
            trail.append(var)
            if rec(cl_list, trail):
                return True
            while len(trail) > snap:
                assign[trail.pop()] = 0
        return False

    if not rec(clauses, []):
        return None
    return [1 if assign[i] == 1 else 0 for i in range(1, num_vars + 1)]

def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    num_vars, num_clauses = map(int, lines[0].split())
    clauses = []
    for ln in lines[1 : 1 + num_clauses]:
        clauses.append(tuple(int(x) for x in ln.split() if int(x) != 0))
    sol = dpll(num_vars, clauses)
    if sol is None:
        sys.stdout.write("UNSAT\n")
    else:
        sys.stdout.write("SAT\n" + " ".join(map(str, sol)) + "\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# 4. Sliding Puzzle (8-Puzzle / 15-Puzzle) Optimal Shortest-Path IDA*
# ===========================================================================

_SLIDE_DIRS: tuple[tuple[str, int, int], ...] = (("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1))
_SLIDE_OPP: dict[str, str] = {"U": "D", "D": "U", "L": "R", "R": "L"}


def _sliding_heuristic(board: list[int], k: int) -> int:
    # Manhattan distance + linear conflict (admissible and strong for 3x3 and 4x4).
    dist = 0
    for idx, val in enumerate(board):
        if val == 0:
            continue
        tr, tc = divmod(val - 1, k)
        r, c = divmod(idx, k)
        dist += abs(r - tr) + abs(c - tc)
    # Row linear conflicts
    for r in range(k):
        row_targets: list[int] = []
        for c in range(k):
            val = board[r * k + c]
            if val != 0 and (val - 1) // k == r:
                row_targets.append((val - 1) % k)
        for i in range(len(row_targets)):
            for j in range(i + 1, len(row_targets)):
                if row_targets[i] > row_targets[j]:
                    dist += 2
    # Col linear conflicts
    for c in range(k):
        col_targets: list[int] = []
        for r in range(k):
            val = board[r * k + c]
            if val != 0 and (val - 1) % k == c:
                col_targets.append((val - 1) // k)
        for i in range(len(col_targets)):
            for j in range(i + 1, len(col_targets)):
                if col_targets[i] > col_targets[j]:
                    dist += 2
    return dist


def _ida_star_sliding(start: list[int], k: int) -> str:
    goal = list(range(1, k * k)) + [0]
    if start == goal:
        return "EMPTY"
    board = list(start)
    z0 = board.index(0)
    bound = _sliding_heuristic(board, k)
    path: list[str] = []

    def dfs(z: int, g: int, prev: str) -> int:
        h = _sliding_heuristic(board, k)
        f = g + h
        if f > bound:
            return f
        if h == 0:
            return -1
        zr, zc = divmod(z, k)
        nxt_bound = 10**9
        for ch, dr, dc in _SLIDE_DIRS:
            if prev and _SLIDE_OPP[prev] == ch:
                continue
            nr, nc = zr + dr, zc + dc
            if 0 <= nr < k and 0 <= nc < k:
                nz = nr * k + nc
                board[z], board[nz] = board[nz], board[z]
                path.append(ch)
                t = dfs(nz, g + 1, ch)
                if t == -1:
                    return -1
                if t < nxt_bound:
                    nxt_bound = t
                path.pop()
                board[z], board[nz] = board[nz], board[z]
        return nxt_bound

    while True:
        t = dfs(z0, 0, "")
        if t == -1:
            return "".join(path)
        bound = t


def _gen_sliding_puzzle(rng: random.Random, n: int, variant: str) -> str:
    k = 4 if variant == "fifteen_4x4" else 3
    steps = max(2, min(14 if k == 3 else 18, n))
    board = list(range(1, k * k)) + [0]
    z = k * k - 1
    prev = ""
    for _ in range(steps):
        zr, zc = divmod(z, k)
        cands = []
        for ch, dr, dc in _SLIDE_DIRS:
            if prev and _SLIDE_OPP[prev] == ch:
                continue
            nr, nc = zr + dr, zc + dc
            if 0 <= nr < k and 0 <= nc < k:
                cands.append((ch, nr * k + nc))
        ch, nz = rng.choice(cands)
        board[z], board[nz] = board[nz], board[z]
        z = nz
        prev = ch
    lines = [str(k)]
    for r in range(k):
        lines.append(" ".join(str(board[r * k + c]) for c in range(k)))
    return "\n".join(lines) + "\n"


def _oracle_sliding_puzzle(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    k = toks[0]
    board = toks[1 : 1 + k * k]
    return _ida_star_sliding(board, k) + "\n"


def _verify_sliding_puzzle(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    toks = [int(x) for x in stdin_text.split()]
    k = toks[0]
    board = list(toks[1 : 1 + k * k])
    goal = list(range(1, k * k)) + [0]
    opt_s = oracle_out.strip()
    opt_len = 0 if opt_s == "EMPTY" else len(opt_s)
    move_s = cand_out.strip()
    if not move_s:
        return False, 0.0, "expected moves or EMPTY"
    moves = "" if move_s == "EMPTY" else move_s
    z = board.index(0)
    dmap = {ch: (dr, dc) for ch, dr, dc in _SLIDE_DIRS}
    for step_i, ch in enumerate(moves):
        if ch not in dmap:
            return False, 0.0, f"illegal move char {ch!r} at step {step_i}"
        dr, dc = dmap[ch]
        zr, zc = divmod(z, k)
        nr, nc = zr + dr, zc + dc
        if not (0 <= nr < k and 0 <= nc < k):
            return False, 0.0, f"out-of-bounds move {ch} at step {step_i}"
        nz = nr * k + nc
        board[z], board[nz] = board[nz], board[z]
        z = nz
    if board != goal:
        return False, 0.0, "final board is not solved"
    if len(moves) > opt_len:
        return False, 0.0, f"suboptimal length {len(moves)} > optimal {opt_len}"
    return True, 1.0, "ok"


_SLIDING_PUZZLE_PY = r"""
import sys

DIRS = (("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1))
OPP = {"U": "D", "D": "U", "L": "R", "R": "L"}

def heuristic(board, k):
    dist = 0
    for idx, val in enumerate(board):
        if val:
            tr, tc = divmod(val - 1, k)
            r, c = divmod(idx, k)
            dist += abs(r - tr) + abs(c - tc)
    for r in range(k):
        rt = [(board[r * k + c] - 1) % k for c in range(k) if board[r * k + c] and (board[r * k + c] - 1) // k == r]
        for i in range(len(rt)):
            for j in range(i + 1, len(rt)):
                if rt[i] > rt[j]:
                    dist += 2
    for c in range(k):
        ct = [(board[r * k + c] - 1) // k for r in range(k) if board[r * k + c] and (board[r * k + c] - 1) % k == c]
        for i in range(len(ct)):
            for j in range(i + 1, len(ct)):
                if ct[i] > ct[j]:
                    dist += 2
    return dist

def solve(board, k):
    goal = list(range(1, k * k)) + [0]
    if board == goal:
        return "EMPTY"
    z0 = board.index(0)
    bound = heuristic(board, k)
    path = []

    def dfs(z, g, prev):
        h = heuristic(board, k)
        f = g + h
        if f > bound:
            return f
        if h == 0:
            return -1
        zr, zc = divmod(z, k)
        nxt_b = 10**9
        for ch, dr, dc in DIRS:
            if prev and OPP[prev] == ch:
                continue
            nr, nc = zr + dr, zc + dc
            if 0 <= nr < k and 0 <= nc < k:
                nz = nr * k + nc
                board[z], board[nz] = board[nz], board[z]
                path.append(ch)
                t = dfs(nz, g + 1, ch)
                if t == -1:
                    return -1
                if t < nxt_b:
                    nxt_b = t
                path.pop()
                board[z], board[nz] = board[nz], board[z]
        return nxt_b

    while True:
        t = dfs(z0, 0, "")
        if t == -1:
            return "".join(path)
        bound = t

def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    k = toks[0]
    board = toks[1 : 1 + k * k]
    sys.stdout.write(solve(board, k) + "\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# 5. Sokoban Shortest-Step Planner (BFS + Deadlock Pruning)
# ===========================================================================


def _parse_sokoban(stdin_text: str) -> tuple[int, int, set[tuple[int, int]], frozenset[tuple[int, int]], tuple[int, int], frozenset[tuple[int, int]]]:
    lines = stdin_text.splitlines()
    h, w = map(int, lines[0].split())
    walls: set[tuple[int, int]] = set()
    goals: set[tuple[int, int]] = set()
    boxes: set[tuple[int, int]] = set()
    player = (1, 1)
    for r in range(h):
        row = lines[1 + r].ljust(w)
        for c in range(w):
            ch = row[c]
            if ch == "#":
                walls.add((r, c))
            elif ch == ".":
                goals.add((r, c))
            elif ch == "$":
                boxes.add((r, c))
            elif ch == "@":
                player = (r, c)
            elif ch == "*":
                goals.add((r, c))
                boxes.add((r, c))
            elif ch == "+":
                goals.add((r, c))
                player = (r, c)
    return h, w, walls, frozenset(goals), player, frozenset(boxes)


def _sokoban_bfs(h: int, w: int, walls: set[tuple[int, int]], goals: frozenset[tuple[int, int]], player: tuple[int, int], boxes: frozenset[tuple[int, int]]) -> str:
    if boxes == goals:
        return "EMPTY"
    # Precompute simple corner deadlocks (non-goal cell with two orthogonal adjacent walls).
    dead: set[tuple[int, int]] = set()
    for r in range(h):
        for c in range(w):
            if (r, c) in walls or (r, c) in goals:
                continue
            up = (r - 1, c) in walls
            dn = (r + 1, c) in walls
            lt = (r, c - 1) in walls
            rt = (r, c + 1) in walls
            if (up or dn) and (lt or rt):
                dead.add((r, c))

    start = (player, boxes)
    q = collections.deque([(start, "")])
    seen = {start}
    while q:
        (pr, pc), bset, path = q[0][0][0], q[0][0][1], q[0][1]
        q.popleft()
        for ch, dr, dc in _SLIDE_DIRS:
            nr, nc = pr + dr, pc + dc
            if (nr, nc) in walls:
                continue
            if (nr, nc) in bset:
                br, bc = nr + dr, nc + dc
                if (br, bc) in walls or (br, bc) in bset or (br, bc) in dead:
                    continue
                nb = (bset - {(nr, nc)}) | {(br, bc)}
                if nb == goals:
                    return path + ch
                st = ((nr, nc), nb)
            else:
                st = ((nr, nc), bset)
            if st not in seen:
                seen.add(st)
                q.append((st, path + ch))
    raise ValueError("Unsolvable Sokoban board")


def _gen_sokoban(rng: random.Random, n: int, variant: str) -> str:
    # Build a clean room with guaranteed-solvable reverse pulls from solved state.
    h, w = (6, 7) if variant == "compact_room" else (7, 8)
    num_boxes = 1 if n <= 4 else 2
    walls: set[tuple[int, int]] = set()
    for r in range(h):
        for c in range(w):
            if r == 0 or r == h - 1 or c == 0 or c == w - 1:
                walls.add((r, c))
    if variant == "pillar_corridor":
        walls.add((2, 3))
        walls.add((4, 4))
    free = [(r, c) for r in range(1, h - 1) for c in range(1, w - 1) if (r, c) not in walls]
    # Pick goals in interior cells so reverse pulls have space.
    interior = [(r, c) for (r, c) in free if 1 <= r <= h - 2 and 1 <= c <= w - 2]
    chosen = rng.sample(interior, num_boxes + 1)
    goals = set(chosen[:num_boxes])
    boxes = set(goals)
    player = chosen[num_boxes]
    # Reverse-pull scramble (guaranteed solvable in <= steps moves!).
    pulls = max(4, min(14, n + 4))
    for _ in range(pulls * 3):
        if pulls <= 0:
            break
        # Either walk player or pull an adjacent box.
        pr, pc = player
        pull_moves = []
        walk_moves = []
        for _, dr, dc in _SLIDE_DIRS:
            np = (pr + dr, pc + dc)
            if np in walls or np in boxes:
                continue
            walk_moves.append(np)
            adj_box = (pr - dr, pc - dc)
            if adj_box in boxes:
                pull_moves.append((np, adj_box))
        if pull_moves and rng.random() < 0.7:
            np, old_b = rng.choice(pull_moves)
            boxes.remove(old_b)
            boxes.add(player)
            player = np
            pulls -= 1
        elif walk_moves:
            player = rng.choice(walk_moves)

    lines = [f"{h} {w}"]
    for r in range(h):
        row_chars = []
        for c in range(w):
            pos = (r, c)
            if pos in walls:
                row_chars.append("#")
            elif pos == player and pos in goals:
                row_chars.append("+")
            elif pos == player:
                row_chars.append("@")
            elif pos in boxes and pos in goals:
                row_chars.append("*")
            elif pos in boxes:
                row_chars.append("$")
            elif pos in goals:
                row_chars.append(".")
            else:
                row_chars.append(" ")
        lines.append("".join(row_chars))
    return "\n".join(lines) + "\n"


def _oracle_sokoban(stdin_text: str) -> str:
    return _sokoban_bfs(*_parse_sokoban(stdin_text)) + "\n"


def _verify_sokoban(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    _, _, walls, goals, player, boxes_f = _parse_sokoban(stdin_text)
    boxes = set(boxes_f)
    opt_s = oracle_out.strip()
    opt_len = 0 if opt_s == "EMPTY" else len(opt_s)
    move_s = cand_out.strip()
    if not move_s:
        return False, 0.0, "expected moves or EMPTY"
    moves = "" if move_s == "EMPTY" else move_s
    dmap = {ch: (dr, dc) for ch, dr, dc in _SLIDE_DIRS}
    pr, pc = player
    for i, ch in enumerate(moves):
        if ch not in dmap:
            return False, 0.0, f"illegal move {ch!r} at step {i}"
        dr, dc = dmap[ch]
        nr, nc = pr + dr, pc + dc
        if (nr, nc) in walls:
            return False, 0.0, f"walked into wall at step {i}"
        if (nr, nc) in boxes:
            br, bc = nr + dr, nc + dc
            if (br, bc) in walls or (br, bc) in boxes:
                return False, 0.0, f"illegal box push at step {i}"
            boxes.remove((nr, nc))
            boxes.add((br, bc))
        pr, pc = nr, nc
    if frozenset(boxes) != goals:
        return False, 0.0, "not all boxes on goals"
    if len(moves) > opt_len:
        return False, 0.0, f"suboptimal plan {len(moves)} > optimal {opt_len}"
    return True, 1.0, "ok"


_SOKOBAN_PY = r"""
import collections, sys

DIRS = (("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1))

def main() -> None:
    lines = sys.stdin.read().splitlines()
    h, w = map(int, lines[0].split())
    walls, goals, boxes = set(), set(), set()
    player = (1, 1)
    for r in range(h):
        row = lines[1 + r].ljust(w)
        for c in range(w):
            ch = row[c]
            if ch == "#": walls.add((r, c))
            elif ch == ".": goals.add((r, c))
            elif ch == "$": boxes.add((r, c))
            elif ch == "@": player = (r, c)
            elif ch == "*": goals.add((r, c)); boxes.add((r, c))
            elif ch == "+": goals.add((r, c)); player = (r, c)
    goals_f = frozenset(goals)
    boxes_f = frozenset(boxes)
    if boxes_f == goals_f:
        sys.stdout.write("EMPTY\n")
        return
    dead = set()
    for r in range(h):
        for c in range(w):
            if (r, c) in walls or (r, c) in goals_f:
                continue
            if (((r - 1, c) in walls or (r + 1, c) in walls) and ((r, c - 1) in walls or (r, c + 1) in walls)):
                dead.add((r, c))
    start = (player, boxes_f)
    q = collections.deque([(start, "")])
    seen = {start}
    while q:
        ((pr, pc), bset), path = q.popleft()
        for ch, dr, dc in DIRS:
            nr, nc = pr + dr, pc + dc
            if (nr, nc) in walls:
                continue
            if (nr, nc) in bset:
                br, bc = nr + dr, nc + dc
                if (br, bc) in walls or (br, bc) in bset or (br, bc) in dead:
                    continue
                nb = (bset - {(nr, nc)}) | {(br, bc)}
                if nb == goals_f:
                    sys.stdout.write(path + ch + "\n")
                    return
                st = ((nr, nc), nb)
            else:
                st = ((nr, nc), bset)
            if st not in seen:
                seen.add(st)
                q.append((st, path + ch))

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# 6. Rush Hour 6x6 Optimal Slide Solver (State-Space BFS)
# ===========================================================================


def _parse_rush_hour(stdin_text: str) -> list[tuple[int, int, int, str]]:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    n = int(lines[0])
    cars: list[tuple[int, int, int, str]] = []
    for ln in lines[1 : 1 + n]:
        r, c, length, d = ln.split()
        cars.append((int(r), int(c), int(length), d))
    return cars


def _rush_hour_bfs(cars: list[tuple[int, int, int, str]]) -> list[tuple[int, int]]:
    # Each car moves only along its axis: store single coordinate (col if H else row).
    n = len(cars)
    fixed = [(r if d == "H" else c, length, d) for (r, c, length, d) in cars]
    start = tuple(c if d == "H" else r for (r, c, _, d) in cars)
    if start[0] == 4:
        return []
    q = collections.deque([start])
    parent: dict[tuple[int, ...], tuple[tuple[int, ...] | None, tuple[int, int] | None]] = {start: (None, None)}

    while q:
        st = q.popleft()
        # Build 6x6 occupancy grid
        occ = [[-1] * 6 for _ in range(6)]
        for vid in range(n):
            f_ax, length, d = fixed[vid]
            pos = st[vid]
            if d == "H":
                for k in range(length):
                    occ[f_ax][pos + k] = vid
            else:
                for k in range(length):
                    occ[pos + k][f_ax] = vid
        for vid in range(n):
            f_ax, length, d = fixed[vid]
            pos = st[vid]
            for delta in (-1, 1):
                npos = pos + delta
                if npos < 0 or npos + length > 6:
                    continue
                check_cell = (f_ax, npos if delta == -1 else pos + length) if d == "H" else (npos if delta == -1 else pos + length, f_ax)
                if occ[check_cell[0]][check_cell[1]] != -1:
                    continue
                nst = st[:vid] + (npos,) + st[vid + 1 :]
                if nst in parent:
                    continue
                parent[nst] = (st, (vid, delta))
                if vid == 0 and npos == 4:
                    moves: list[tuple[int, int]] = []
                    cur: tuple[int, ...] | None = nst
                    while cur is not None:
                        prev, mv = parent[cur]
                        if mv is not None:
                            moves.append(mv)
                        cur = prev
                    moves.reverse()
                    return moves
                q.append(nst)
    raise ValueError("Unsolvable Rush Hour board")


def _gen_rush_hour(rng: random.Random, n: int, variant: str) -> str:
    # Start solved: red car 0 at (2, 4) len 2 H. Add non-overlapping cars then scramble via valid slides.
    cars: list[list[Any]] = [[2, 4, 2, "H"]]
    occ = [[False] * 6 for _ in range(6)]
    occ[2][4] = occ[2][5] = True

    def try_place(r: int, c: int, length: int, d: str) -> bool:
        cells = [(r, c + k) for k in range(length)] if d == "H" else [(r + k, c) for k in range(length)]
        if any(not (0 <= rr < 6 and 0 <= cc < 6) or occ[rr][cc] for rr, cc in cells):
            return False
        for rr, cc in cells:
            occ[rr][cc] = True
        cars.append([r, c, length, d])
        return True

    target_cars = max(4, min(9, n))
    attempts = 0
    while len(cars) < target_cars and attempts < 200:
        attempts += 1
        d = "V" if (variant == "vertical_jam" and rng.random() < 0.7) else rng.choice(("H", "V"))
        length = rng.choice((2, 2, 3))
        if d == "H":
            r = rng.choice([0, 1, 3, 4, 5])  # Don't block red car's own row with another H car
            c = rng.randrange(0, 7 - length)
        else:
            r = rng.randrange(0, 7 - length)
            c = rng.randrange(0, 6)
        try_place(r, c, length, d)

    # Scramble with random legal slides, biasing red car left so puzzle is non-trivial.
    for _ in range(max(12, n * 4)):
        grid = [[-1] * 6 for _ in range(6)]
        for vid, (r, c, length, d) in enumerate(cars):
            for k in range(length):
                if d == "H":
                    grid[r][c + k] = vid
                else:
                    grid[r + k][c] = vid
        moves = []
        for vid, (r, c, length, d) in enumerate(cars):
            for delta in (-1, 1):
                if d == "H":
                    nc = c + delta
                    if 0 <= nc and nc + length <= 6:
                        chk = nc if delta == -1 else c + length
                        if grid[r][chk] == -1:
                            weight = 4 if (vid == 0 and delta == -1) else 1
                            moves.extend([(vid, delta)] * weight)
                else:
                    nr = r + delta
                    if 0 <= nr and nr + length <= 6:
                        chk = nr if delta == -1 else r + length
                        if grid[chk][c] == -1:
                            moves.append((vid, delta))
        if not moves:
            break
        vid, delta = rng.choice(moves)
        if cars[vid][3] == "H":
            cars[vid][1] += delta
        else:
            cars[vid][0] += delta

    lines = [str(len(cars))]
    for r, c, length, d in cars:
        lines.append(f"{r} {c} {length} {d}")
    return "\n".join(lines) + "\n"


def _oracle_rush_hour(stdin_text: str) -> str:
    moves = _rush_hour_bfs(_parse_rush_hour(stdin_text))
    lines = [str(len(moves))] + [f"{vid} {delta}" for vid, delta in moves]
    return "\n".join(lines) + "\n"


def _verify_rush_hour(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    cars = [list(x) for x in _parse_rush_hour(stdin_text)]
    opt_m = int(oracle_out.splitlines()[0].strip())
    lines = [ln.strip() for ln in cand_out.splitlines() if ln.strip()]
    if not lines:
        return False, 0.0, "empty output"
    try:
        m = int(lines[0])
    except ValueError:
        return False, 0.0, "invalid move count"
    if len(lines) != 1 + m:
        return False, 0.0, f"declared {m} moves but got {len(lines) - 1} lines"
    for step in range(m):
        parts = lines[1 + step].split()
        if len(parts) != 2:
            return False, 0.0, f"malformed move at step {step}"
        try:
            vid, delta = int(parts[0]), int(parts[1])
        except ValueError:
            return False, 0.0, f"non-integer move at step {step}"
        if not (0 <= vid < len(cars)) or delta not in (-1, 1):
            return False, 0.0, f"invalid move ({vid}, {delta}) at step {step}"
        if cars[vid][3] == "H":
            cars[vid][1] += delta
        else:
            cars[vid][0] += delta
        occ: set[tuple[int, int]] = set()
        for r, c, length, d in cars:
            for k in range(length):
                cell = (r, c + k) if d == "H" else (r + k, c)
                if not (0 <= cell[0] < 6 and 0 <= cell[1] < 6) or cell in occ:
                    return False, 0.0, f"collision/OOB at step {step}"
                occ.add(cell)
    if not (cars[0][0] == 2 and cars[0][1] == 4):
        return False, 0.0, f"red car ended at ({cars[0][0]}, {cars[0][1]}), expected (2, 4)"
    if m > opt_m:
        return False, 0.0, f"suboptimal slide count {m} > optimal {opt_m}"
    return True, 1.0, "ok"


_RUSH_HOUR_PY = r"""
import collections, sys

def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    n = int(lines[0])
    fixed = []
    start = []
    for ln in lines[1 : 1 + n]:
        r, c, length, d = ln.split()
        r, c, length = int(r), int(c), int(length)
        fixed.append((r if d == "H" else c, length, d))
        start.append(c if d == "H" else r)
    start_t = tuple(start)
    if start_t[0] == 4:
        sys.stdout.write("0\n")
        return
    q = collections.deque([start_t])
    parent = {start_t: (None, None)}
    while q:
        st = q.popleft()
        occ = [[-1] * 6 for _ in range(6)]
        for vid in range(n):
            f_ax, length, d = fixed[vid]
            pos = st[vid]
            if d == "H":
                for k in range(length): occ[f_ax][pos + k] = vid
            else:
                for k in range(length): occ[pos + k][f_ax] = vid
        for vid in range(n):
            f_ax, length, d = fixed[vid]
            pos = st[vid]
            for delta in (-1, 1):
                npos = pos + delta
                if npos < 0 or npos + length > 6:
                    continue
                cr, cc = (f_ax, npos if delta == -1 else pos + length) if d == "H" else (npos if delta == -1 else pos + length, f_ax)
                if occ[cr][cc] != -1:
                    continue
                nst = st[:vid] + (npos,) + st[vid + 1 :]
                if nst in parent:
                    continue
                parent[nst] = (st, (vid, delta))
                if vid == 0 and npos == 4:
                    moves = []
                    cur = nst
                    while cur is not None:
                        prev, mv = parent[cur]
                        if mv is not None: moves.append(mv)
                        cur = prev
                    moves.reverse()
                    out = [str(len(moves))] + [f"{v} {dl}" for v, dl in moves]
                    sys.stdout.write("\n".join(out) + "\n")
                    return
                q.append(nst)

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# 7. Exact Graph Coloring / Chromatic Number (DSATUR + Branch-and-Bound)
# ===========================================================================


def _dsatur_exact_coloring(n: int, adj_masks: list[int]) -> tuple[int, list[int]]:
    # Greedy DSATUR upper bound first, then exact DSATUR branch-and-bound with symmetry breaking.
    deg = [m.bit_count() for m in adj_masks]
    best_k = n + 1
    best_col = list(range(n))

    colors = [-1] * n
    # Initial greedy DSATUR upper bound
    sat_mask = [0] * n
    for _ in range(n):
        u = max((v for v in range(n) if colors[v] == -1), key=lambda v: (sat_mask[v].bit_count(), deg[v]))
        c = 0
        while (sat_mask[u] >> c) & 1:
            c += 1
        colors[u] = c
        m = adj_masks[u]
        while m:
            lsb = m & -m
            nb = lsb.bit_length() - 1
            sat_mask[nb] |= 1 << c
            m ^= lsb
    best_k = max(colors) + 1 if n else 0
    best_col = list(colors)

    cur_col = [-1] * n
    nb_masks = [0] * n

    def dfs(colored_cnt: int, used_k: int) -> None:
        nonlocal best_k, best_col
        if used_k >= best_k:
            return
        if colored_cnt == n:
            best_k = used_k
            best_col = list(cur_col)
            return
        # DSATUR vertex selection
        u = -1
        best_sat = -1
        best_d = -1
        for v in range(n):
            if cur_col[v] == -1:
                s = nb_masks[v].bit_count()
                if s > best_sat or (s == best_sat and deg[v] > best_d):
                    best_sat = s
                    best_d = deg[v]
                    u = v
        forbidden = nb_masks[u]
        max_try = min(used_k + 1, best_k - 1)
        # Save neighbor masks touched by u
        touched: list[tuple[int, int]] = []
        m = adj_masks[u]
        while m:
            lsb = m & -m
            nb = lsb.bit_length() - 1
            if cur_col[nb] == -1:
                touched.append((nb, nb_masks[nb]))
            m ^= lsb
        for c in range(max_try):
            if (forbidden >> c) & 1:
                continue
            cur_col[u] = c
            bit = 1 << c
            for nb, _ in touched:
                nb_masks[nb] |= bit
            dfs(colored_cnt + 1, max(used_k, c + 1))
            for nb, old_m in touched:
                nb_masks[nb] = old_m
        cur_col[u] = -1

    dfs(0, 0)
    return best_k, best_col


def _gen_graph_coloring(rng: random.Random, n: int, variant: str) -> str:
    n = max(4, min(16, n))
    edges: set[tuple[int, int]] = set()
    if variant == "k_partite_planted":
        k = max(2, min(4, n // 3))
        groups = [i % k for i in range(n)]
        rng.shuffle(groups)
        for u in range(n):
            for v in range(u + 1, n):
                if groups[u] != groups[v] and rng.random() < 0.55:
                    edges.add((u, v))
    elif variant == "wheel_cycle":
        # Odd/even wheel + random chords
        for i in range(1, n):
            edges.add((0, i))
            edges.add((min(i, 1 + (i % (n - 1))), max(i, 1 + (i % (n - 1)))))
        for _ in range(n // 2):
            u, v = rng.sample(range(n), 2)
            edges.add((min(u, v), max(u, v)))
    else:
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < 0.45:
                    edges.add((u, v))
    el = sorted(edges)
    lines = [f"{n} {len(el)}"] + [f"{u} {v}" for u, v in el]
    return "\n".join(lines) + "\n"


def _oracle_graph_coloring(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, m = toks[0], toks[1]
    adj = [0] * n
    p = 2
    for _ in range(m):
        u, v = toks[p], toks[p + 1]
        p += 2
        if u != v:
            adj[u] |= 1 << v
            adj[v] |= 1 << u
    k, cols = _dsatur_exact_coloring(n, adj)
    return f"{k}\n" + " ".join(str(c) for c in cols) + "\n"


def _verify_graph_coloring(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    toks = [int(x) for x in stdin_text.split()]
    n, m = toks[0], toks[1]
    edges = [(toks[2 + 2 * i], toks[3 + 2 * i]) for i in range(m)]
    opt_k = int(oracle_out.splitlines()[0].strip())
    out_toks = cand_out.split()
    if len(out_toks) != 1 + n:
        return False, 0.0, f"expected K + {n} colors, got {len(out_toks)} tokens"
    try:
        k = int(out_toks[0])
        cols = [int(x) for x in out_toks[1:]]
    except ValueError:
        return False, 0.0, "non-integer color output"
    if k != opt_k:
        return False, 0.0, f"chromatic number {k} != optimal {opt_k}"
    if any(c < 0 or c >= k for c in cols):
        return False, 0.0, f"color out of range [0, {k - 1}]"
    for u, v in edges:
        if u != v and cols[u] == cols[v]:
            return False, 0.0, f"adjacent vertices ({u}, {v}) share color {cols[u]}"
    return True, 1.0, "ok"


_GRAPH_COLORING_PY = r"""
import sys

def dsatur_exact(n, adj):
    deg = [m.bit_count() for m in adj]
    colors = [-1] * n
    sat = [0] * n
    for _ in range(n):
        u = max((v for v in range(n) if colors[v] == -1), key=lambda v: (sat[v].bit_count(), deg[v]))
        c = 0
        while (sat[u] >> c) & 1:
            c += 1
        colors[u] = c
        m = adj[u]
        while m:
            lsb = m & -m
            sat[lsb.bit_length() - 1] |= 1 << c
            m ^= lsb
    best_k = max(colors) + 1 if n else 0
    best_col = list(colors)
    cur = [-1] * n
    nbm = [0] * n

    def dfs(cnt, used_k):
        nonlocal best_k, best_col
        if used_k >= best_k:
            return
        if cnt == n:
            best_k = used_k
            best_col = list(cur)
            return
        u = max((v for v in range(n) if cur[v] == -1), key=lambda v: (nbm[v].bit_count(), deg[v]))
        forb = nbm[u]
        touched = []
        m = adj[u]
        while m:
            lsb = m & -m
            nb = lsb.bit_length() - 1
            if cur[nb] == -1:
                touched.append((nb, nbm[nb]))
            m ^= lsb
        for c in range(min(used_k + 1, best_k - 1)):
            if (forb >> c) & 1:
                continue
            cur[u] = c
            bit = 1 << c
            for nb, _ in touched:
                nbm[nb] |= bit
            dfs(cnt + 1, max(used_k, c + 1))
            for nb, old in touched:
                nbm[nb] = old
        cur[u] = -1

    dfs(0, 0)
    return best_k, best_col

def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, m = toks[0], toks[1]
    adj = [0] * n
    p = 2
    for _ in range(m):
        u, v = toks[p], toks[p + 1]
        p += 2
        if u != v:
            adj[u] |= 1 << v
            adj[v] |= 1 << u
    k, cols = dsatur_exact(n, adj)
    sys.stdout.write(f"{k}\n" + " ".join(map(str, cols)) + "\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# 8. Multi-Heap Impartial Subtraction Game (Sprague-Grundy Theorem)
# ===========================================================================


def _compute_grundy(max_h: int, moves: list[int]) -> list[int]:
    g = [0] * (max_h + 1)
    for x in range(1, max_h + 1):
        seen = set()
        for s in moves:
            if s <= x:
                seen.add(g[x - s])
        mex = 0
        while mex in seen:
            mex += 1
        g[x] = mex
    return g


def _gen_nim_grundy(rng: random.Random, n: int, variant: str) -> str:
    if variant == "powers_of_two":
        sub = [1, 2, 4, 8, 16]
    elif variant == "primes_small":
        sub = [1, 2, 3, 5, 7, 11]
    else:
        sub = sorted(set([1] + [rng.randint(2, 12) for _ in range(4)]))
    t_cnt = max(2, min(40, n))
    max_heap = max(12, min(120, n * 3))
    lines = [str(len(sub)), " ".join(str(x) for x in sub), str(t_cnt)]
    for qi in range(t_cnt):
        h_cnt = rng.randint(2, 6)
        heaps = [rng.randint(0, max_heap) for _ in range(h_cnt)]
        # Guarantee some balanced P-positions (e.g. mirrored heaps) so LOSE is thoroughly tested.
        if qi % 3 == 0:
            half = h_cnt // 2
            heaps = heaps[:half] + heaps[:half]
        lines.append(f"{len(heaps)} " + " ".join(str(x) for x in heaps))
    return "\n".join(lines) + "\n"


def _oracle_nim_grundy(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    moves = [int(x) for x in lines[1].split()]
    t_cnt = int(lines[2])
    queries = [[int(x) for x in lines[3 + i].split()[1:]] for i in range(t_cnt)]
    max_h = max((max(q) for q in queries if q), default=0)
    g = _compute_grundy(max_h, moves)
    out: list[str] = []
    for heaps in queries:
        xr = 0
        for h in heaps:
            xr ^= g[h]
        if xr == 0:
            out.append("LOSE")
        else:
            found = "LOSE"
            for idx, h in enumerate(heaps):
                target = xr ^ g[h]
                for s in moves:
                    if s <= h and g[h - s] == target:
                        found = f"WIN {idx} {s}"
                        break
                if found != "LOSE":
                    break
            out.append(found)
    return "\n".join(out) + "\n"


def _verify_nim_grundy(stdin_text: str, cand_out: str, _oracle_out: str) -> tuple[bool, float, str]:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    moves = [int(x) for x in lines[1].split()]
    move_set = set(moves)
    t_cnt = int(lines[2])
    queries = [[int(x) for x in lines[3 + i].split()[1:]] for i in range(t_cnt)]
    max_h = max((max(q) for q in queries if q), default=0)
    g = _compute_grundy(max_h, moves)
    out_lines = [ln.strip() for ln in cand_out.splitlines() if ln.strip()]
    if len(out_lines) != t_cnt:
        return False, 0.0, f"expected {t_cnt} lines, got {len(out_lines)}"
    for qi, (heaps, ans) in enumerate(zip(queries, out_lines, strict=True)):
        xr = 0
        for h in heaps:
            xr ^= g[h]
        if xr == 0:
            if ans != "LOSE":
                return False, 0.0, f"query {qi}: expected LOSE, got {ans!r}"
        else:
            parts = ans.split()
            if len(parts) != 3 or parts[0] != "WIN":
                return False, 0.0, f"query {qi}: expected 'WIN idx amt', got {ans!r}"
            try:
                idx, amt = int(parts[1]), int(parts[2])
            except ValueError:
                return False, 0.0, f"query {qi}: non-integer move {ans!r}"
            if not (0 <= idx < len(heaps)) or amt not in move_set or amt > heaps[idx]:
                return False, 0.0, f"query {qi}: illegal move ({idx}, {amt})"
            if (xr ^ g[heaps[idx]] ^ g[heaps[idx] - amt]) != 0:
                return False, 0.0, f"query {qi}: move ({idx}, {amt}) does not reach P-position"
    return True, 1.0, "ok"


_NIM_GRUNDY_PY = r"""
import sys

def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    moves = [int(x) for x in lines[1].split()]
    t_cnt = int(lines[2])
    queries = [[int(x) for x in lines[3 + i].split()[1:]] for i in range(t_cnt)]
    max_h = max((max(q) for q in queries if q), default=0)
    g = [0] * (max_h + 1)
    for x in range(1, max_h + 1):
        seen = {g[x - s] for s in moves if s <= x}
        mex = 0
        while mex in seen:
            mex += 1
        g[x] = mex
    out = []
    for heaps in queries:
        xr = 0
        for h in heaps:
            xr ^= g[h]
        if xr == 0:
            out.append("LOSE")
        else:
            ans = "LOSE"
            for i, h in enumerate(heaps):
                need = xr ^ g[h]
                for s in moves:
                    if s <= h and g[h - s] == need:
                        ans = f"WIN {i} {s}"
                        break
                if ans != "LOSE":
                    break
            out.append(ans)
    sys.stdout.write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
""".strip()


GAME_PUZZLE_CATALOG: dict[str, AlgoProblem] = {
    "sudoku_dlx": AlgoProblem(
        problem_id="sudoku_dlx",
        category="games_puzzles",
        title="9x9 Sudoku Exact Solver (Dancing Links / MRV Bitmask Search)",
        statement=(
            "Read T, followed by T 9x9 Sudoku puzzles (each given as 9 lines of 9 digits '0'..'9', '0'=empty). "
            "Output T solved 9x9 grids (9 lines of 9 digits '1'..'9' per puzzle) preserving all given clues."
        ),
        edge_sizes=(1, 2),
        bench_size=6,
        variants=("standard", "hard_minimal", "diagonal_heavy"),
        generate=_gen_sudoku,
        oracle=_oracle_sudoku,
        verify=_verify_sudoku,
        references={"python": _SUDOKU_PY},
        time_limit_s=5.0,
    ),
    "n_queens_exact": AlgoProblem(
        problem_id="n_queens_exact",
        category="games_puzzles",
        title="Large N-Queens Exact Solver (Constructive / Min-Conflicts / Bitmask)",
        statement=(
            "Read a single integer N (N >= 4). Output N space-separated 0-indexed column positions c_0..c_{N-1} "
            "(one queen in row r at column c_r) such that no two queens share a column or diagonal."
        ),
        edge_sizes=(4, 8, 9, 14),
        bench_size=300,
        variants=("general", "mod6_eq2", "mod6_eq3"),
        generate=_gen_n_queens,
        oracle=_oracle_n_queens,
        verify=_verify_n_queens,
        references={"python": _N_QUEENS_PY},
        time_limit_s=5.0,
    ),
    "sat_cdcl": AlgoProblem(
        problem_id="sat_cdcl",
        category="games_puzzles",
        title="3-SAT / CNF Boolean Satisfiability Solver (DPLL / CDCL)",
        statement=(
            "Read `V C` (variables 1..V, C clauses), followed by C lines of non-zero signed literals terminated by 0. "
            "Print `UNSAT` if unsatisfiable, or `SAT` followed by a line of V space-separated bits (0 or 1) for x_1..x_V."
        ),
        edge_sizes=(6, 12, 18),
        bench_size=26,
        variants=("planted_sat", "pigeonhole_unsat", "horn_chain"),
        generate=_gen_sat_cdcl,
        oracle=_oracle_sat_cdcl,
        verify=_verify_sat_cdcl,
        references={"python": _SAT_CDCL_PY},
        time_limit_s=5.0,
    ),
    "sliding_puzzle_astar": AlgoProblem(
        problem_id="sliding_puzzle_astar",
        category="games_puzzles",
        title="8-Puzzle & 15-Puzzle Optimal Shortest-Path Solver (A* / IDA*)",
        statement=(
            "Read K (3 or 4), followed by a KxK board containing 0..K^2-1 (0=blank; goal is 1..K^2-1, 0). "
            "Output a MINIMUM-length string of blank moves from {U,D,L,R} (or `EMPTY` if already solved)."
        ),
        edge_sizes=(4, 8, 12),
        bench_size=16,
        variants=("eight_3x3", "fifteen_4x4"),
        generate=_gen_sliding_puzzle,
        oracle=_oracle_sliding_puzzle,
        verify=_verify_sliding_puzzle,
        references={"python": _SLIDING_PUZZLE_PY},
        time_limit_s=5.0,
    ),
    "sokoban_planner": AlgoProblem(
        problem_id="sokoban_planner",
        category="games_puzzles",
        title="Sokoban Shortest-Step Box-Pushing Planner (BFS / A* + Deadlock Pruning)",
        statement=(
            "Read `H W` followed by H lines of ASCII Sokoban (`#` wall, `.` goal, `@` player, `$` box, `*` box on goal, "
            "`+` player on goal, ` ` floor). Output a MINIMUM-length move string from {U,D,L,R} (or `EMPTY`) placing all boxes on goals."
        ),
        edge_sizes=(3, 6),
        bench_size=10,
        variants=("compact_room", "pillar_corridor"),
        generate=_gen_sokoban,
        oracle=_oracle_sokoban,
        verify=_verify_sokoban,
        references={"python": _SOKOBAN_PY},
        time_limit_s=5.0,
    ),
    "rush_hour_bfs": AlgoProblem(
        problem_id="rush_hour_bfs",
        category="games_puzzles",
        title="Rush Hour 6x6 Optimal Traffic-Jam Solver (State-Space BFS)",
        statement=(
            "Read N vehicles (`r c len dir`, dir in {H,V}) on a 6x6 board where vehicle 0 is the horizontal red car on row 2 (len 2). "
            "Output minimum 1-cell slide count M to bring vehicle 0 to (2, 4), followed by M lines `vid delta` (delta in {-1, +1})."
        ),
        edge_sizes=(4, 6),
        bench_size=8,
        variants=("mixed_jam", "vertical_jam"),
        generate=_gen_rush_hour,
        oracle=_oracle_rush_hour,
        verify=_verify_rush_hour,
        references={"python": _RUSH_HOUR_PY},
        time_limit_s=5.0,
    ),
    "graph_coloring_exact": AlgoProblem(
        problem_id="graph_coloring_exact",
        category="games_puzzles",
        title="Exact Minimum Graph Coloring / Chromatic Number (DSATUR + B&B)",
        statement=(
            "Read `N M` followed by M undirected edges `u v` (0 <= u, v < N). Output line 1: minimum color count K = chi(G); "
            "line 2: N space-separated vertex colors in 0..K-1 with no adjacent vertices sharing a color."
        ),
        edge_sizes=(6, 10, 13),
        bench_size=15,
        variants=("k_partite_planted", "random_dense", "wheel_cycle"),
        generate=_gen_graph_coloring,
        oracle=_oracle_graph_coloring,
        verify=_verify_graph_coloring,
        references={"python": _GRAPH_COLORING_PY},
        time_limit_s=5.0,
    ),
    "nim_sprague_grundy": AlgoProblem(
        problem_id="nim_sprague_grundy",
        category="games_puzzles",
        title="Impartial Multi-Heap Subtraction Games (Sprague-Grundy Solver)",
        statement=(
            "Read K, K allowed positive subtraction sizes S, then T queries each `H a_0..a_{H-1}`. "
            "For each query print `LOSE` if the state is a P-position (Grundy XOR = 0), else `WIN <heap_idx> <subtract_amt>` "
            "for ANY legal move landing in a P-position."
        ),
        edge_sizes=(4, 12),
        bench_size=36,
        variants=("random_sub", "powers_of_two", "primes_small"),
        generate=_gen_nim_grundy,
        oracle=_oracle_nim_grundy,
        verify=_verify_nim_grundy,
        references={"python": _NIM_GRUNDY_PY},
        time_limit_s=5.0,
    ),
}

# Register all 8 puzzle/game solvers directly into ALGO_CATALOG for unified MultiLangAlgoBenchEnv grading.
ALGO_CATALOG.update(GAME_PUZZLE_CATALOG)


# ===========================================================================
# Shared Persistent Sandboxed Line-Protocol Process Helper (for Bot Arenas)
# ===========================================================================


class PersistentSandboxBot:
    """Compiles a candidate bot inside ``bwrap`` and drives it over a persistent stdin/stdout line protocol."""

    def __init__(
        self,
        source_code: str,
        language: str,
        *,
        runner: SandboxRunner | None = None,
        build_timeout_s: float = 25.0,
        mem_limit_mb: int = 1024,
    ) -> None:
        self.source_code = source_code
        self.language = language.lower().strip()
        self.spec: CompilerSpec = resolve_best_compiler(self.language)
        self.runner = runner or SandboxRunner()
        self.build_timeout_s = build_timeout_s
        self.mem_limit_mb = mem_limit_mb
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self.build_warnings: int = 0
        self.build_error: str | None = None
        self.total_query_s: float = 0.0
        self.query_count: int = 0

    def __enter__(self) -> PersistentSandboxBot:
        use_bwrap = self.runner.use_bwrap()
        self._tmpdir = tempfile.TemporaryDirectory(prefix=f"rlvr_bot_{self.language}_")
        wd = pathlib.Path(self._tmpdir.name)
        (wd / self.spec.source_name).write_text(self.source_code, encoding="utf-8")
        env_map = dict(self.spec.env_overrides)
        if self.spec.compile_argv is not None:
            bres = self.runner.run(
                self.spec.compile_argv,
                workdir=wd,
                timeout_s=self.build_timeout_s,
                mem_limit_mb=2048,
                env=env_map,
                pin_core=True,
            )
            stderr_txt = bres.stderr.decode("utf-8", errors="replace")
            self.build_warnings = sum(1 for ln in stderr_txt.splitlines() if "warning:" in ln.lower())
            if bres.timed_out or bres.returncode != 0:
                self.build_error = f"build_failed rc={bres.returncode}: {stderr_txt[:400]}"
                return self

        # Build persistent bwrap command mirroring SandboxRunner (read-only workdir, --unshare-net, pinned core).
        jail_wd = "/sandbox" if use_bwrap else str(wd)
        host_home = pathlib.Path.home()
        clean_env: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": f"{jail_wd}/.home",
            "TMPDIR": f"{jail_wd}/.tmp",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONUNBUFFERED": "1",
        }
        clean_env.update(env_map)
        (wd / ".home").mkdir(exist_ok=True)
        (wd / ".tmp").mkdir(exist_ok=True)

        full_argv: list[str] = []
        if self.runner.core is not None and self.runner.taskset_path:
            full_argv.extend([self.runner.taskset_path, "-c", str(self.runner.core)])
        if use_bwrap and self.runner.bwrap_path:
            full_argv.extend([self.runner.bwrap_path, "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-net", "--die-with-parent"])
            seen: set[str] = set()
            base_ro = ["/usr", "/usr/local", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt"]
            ro_dirs: list[str] = list(base_ro)
            # Bind toolchain roots (parent.parent BEFORE parent so symlink chains inside .venv/uv resolve cleanly).
            if self.spec.run_argv and os.path.isabs(self.spec.run_argv[0]) and os.path.exists(self.spec.run_argv[0]):
                exe_real = os.path.realpath(self.spec.run_argv[0])
                for p0 in (self.spec.run_argv[0], exe_real):
                    for cand in (str(pathlib.Path(p0).parent.parent), str(pathlib.Path(p0).parent)):
                        if cand not in ("/", *base_ro):
                            ro_dirs.append(cand)
            for path_entry in clean_env.get("PATH", "").split(":"):
                if not path_entry:
                    continue
                p_obj = pathlib.Path(path_entry)
                if p_obj.exists():
                    root_bind = str(p_obj.parent if p_obj.name == "bin" else p_obj)
                    if root_bind not in ("/", *base_ro) and root_bind != str(wd):
                        ro_dirs.append(root_bind)
            for env_var, sub in (("RUSTUP_HOME", ".rustup"), ("CARGO_HOME", ".cargo")):
                val = os.environ.get(env_var) or str(host_home / sub)
                if os.path.exists(val):
                    ro_dirs.extend([val, os.path.realpath(val)])
            for p in ro_dirs:
                if p and os.path.exists(p) and p not in seen and not any(p.startswith(b + "/") for b in seen):
                    full_argv.extend(["--ro-bind", p, p])
                    seen.add(p)
            full_argv.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])
            full_argv.extend(["--ro-bind", str(wd), jail_wd, "--chdir", jail_wd, "--"])
            full_argv.extend(self.spec.run_argv)
            cwd_arg = None
        else:
            full_argv.extend(self.spec.run_argv)
            cwd_arg = str(wd)

        self._proc = subprocess.Popen(
            full_argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd_arg,
            env=clean_env,
        )
        return self

    def query(self, line: str, *, timeout_s: float = 0.5) -> tuple[str | None, str]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            return None, "bot_not_started"
        if self._proc.poll() is not None:
            return None, f"bot_exited_early rc={self._proc.returncode}"
        t0 = time.perf_counter()
        try:
            self._proc.stdin.write((line.rstrip("\n") + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except BrokenPipeError:
            return None, "broken_pipe"
        fd = self._proc.stdout.fileno()
        buf = bytearray()
        deadline = t0 + timeout_s
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                return None, f"move_timeout>{timeout_s:.2f}s"
            rlist, _, _ = select.select([fd], [], [], rem)
            if not rlist:
                return None, f"move_timeout>{timeout_s:.2f}s"
            chunk = os.read(fd, 1)
            if not chunk:
                err_tail = ""
                if self._proc.stderr is not None:
                    try:
                        r2, _, _ = select.select([self._proc.stderr.fileno()], [], [], 0.05)
                        if r2:
                            err_tail = os.read(self._proc.stderr.fileno(), 512).decode("utf-8", errors="replace").strip()
                    except OSError:
                        pass
                return None, f"eof_from_bot{': ' + err_tail if err_tail else ''}"
            if chunk == b"\n":
                break
            buf.extend(chunk)
            if len(buf) > 4096:
                return None, "line_too_long"
        self.total_query_s += time.perf_counter() - t0
        self.query_count += 1
        return buf.decode("utf-8", errors="replace").strip(), "ok"

    def __exit__(self, *exc: Any) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin and self._proc.poll() is None:
                    self._proc.stdin.write(b"QUIT\n")
                    self._proc.stdin.flush()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=0.5)
            self._proc = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


# ===========================================================================
# 9. Adversarial Connect-4 Bot Arena (6x7, Alpha-Beta + Tactics)
# ===========================================================================

_C4_ROWS, _C4_COLS = 6, 7
_C4_ORDER = (3, 2, 4, 1, 5, 0, 6)


def _c4_drop(board: list[list[int]], col: int, player: int) -> int:
    for r in range(_C4_ROWS - 1, -1, -1):
        if board[r][col] == 0:
            board[r][col] = player
            return r
    return -1


def _c4_is_win(board: list[list[int]], player: int) -> bool:
    for r in range(_C4_ROWS):
        for c in range(_C4_COLS - 3):
            if board[r][c] == board[r][c + 1] == board[r][c + 2] == board[r][c + 3] == player:
                return True
    for r in range(_C4_ROWS - 3):
        for c in range(_C4_COLS):
            if board[r][c] == board[r + 1][c] == board[r + 2][c] == board[r + 3][c] == player:
                return True
    for r in range(_C4_ROWS - 3):
        for c in range(_C4_COLS - 3):
            if board[r][c] == board[r + 1][c + 1] == board[r + 2][c + 2] == board[r + 3][c + 3] == player:
                return True
            if board[r + 3][c] == board[r + 2][c + 1] == board[r + 1][c + 2] == board[r][c + 3] == player:
                return True
    return False


def _c4_legal(board: list[list[int]]) -> list[int]:
    return [c for c in _C4_ORDER if board[0][c] == 0]


def _c4_eval(board: list[list[int]], me: int) -> int:
    opp = 3 - me
    score = 0
    for r in range(_C4_ROWS):
        if board[r][3] == me:
            score += 3
        elif board[r][3] == opp:
            score -= 3
    # Score every 4-cell window
    def score_win(vals: tuple[int, int, int, int]) -> int:
        mc = vals.count(me)
        oc = vals.count(opp)
        if mc and oc:
            return 0
        if mc == 3:
            return 12
        if mc == 2:
            return 3
        if oc == 3:
            return -14
        if oc == 2:
            return -3
        return 0

    for r in range(_C4_ROWS):
        for c in range(_C4_COLS - 3):
            score += score_win((board[r][c], board[r][c + 1], board[r][c + 2], board[r][c + 3]))
    for r in range(_C4_ROWS - 3):
        for c in range(_C4_COLS):
            score += score_win((board[r][c], board[r + 1][c], board[r + 2][c], board[r + 3][c]))
    for r in range(_C4_ROWS - 3):
        for c in range(_C4_COLS - 3):
            score += score_win((board[r][c], board[r + 1][c + 1], board[r + 2][c + 2], board[r + 3][c + 3]))
            score += score_win((board[r + 3][c], board[r + 2][c + 1], board[r + 1][c + 2], board[r][c + 3]))
    return score


def _c4_alphabeta(board: list[list[int]], player: int, depth: int) -> int:
    legal = _c4_legal(board)
    opp = 3 - player
    # Immediate win or immediate block fast-path
    for c in legal:
        r = _c4_drop(board, c, player)
        win = _c4_is_win(board, player)
        board[r][c] = 0
        if win:
            return c
    if depth <= 1:
        for c in legal:
            r = _c4_drop(board, c, opp)
            win = _c4_is_win(board, opp)
            board[r][c] = 0
            if win:
                return c
        return legal[0]

    def negamax(p: int, d: int, alpha: int, beta: int) -> int:
        op = 3 - p
        if _c4_is_win(board, op):
            return -100000 - d
        moves = _c4_legal(board)
        if not moves:
            return 0
        if d == 0:
            return _c4_eval(board, p)
        best = -10**9
        for col in moves:
            rr = _c4_drop(board, col, p)
            val = -negamax(op, d - 1, -beta, -alpha)
            board[rr][col] = 0
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    best_col = legal[0]
    best_val = -10**9
    alpha = -10**9
    for col in legal:
        r = _c4_drop(board, col, player)
        val = -negamax(opp, depth - 1, -10**9, -alpha)
        board[r][col] = 0
        if val > best_val:
            best_val = val
            best_col = col
        if val > alpha:
            alpha = val
    return best_col


def _c4_serialize(board: list[list[int]], side: int) -> str:
    chars = {0: ".", 1: "1", 2: "2"}
    s = "".join(chars[board[r][c]] for r in range(_C4_ROWS) for c in range(_C4_COLS))
    return f"{s} {side}"


def _c4_from_moves(seq: tuple[int, ...]) -> tuple[list[list[int]], int]:
    b = [[0] * _C4_COLS for _ in range(_C4_ROWS)]
    side = 1
    for col in seq:
        _c4_drop(b, col, side)
        side = 3 - side
    return b, side


_C4_STRONG_PY = r"""
import sys

ROWS, COLS = 6, 7
ORDER = (3, 2, 4, 1, 5, 0, 6)

def drop(b, c, p):
    for r in range(ROWS - 1, -1, -1):
        if b[r][c] == 0:
            b[r][c] = p
            return r
    return -1

def is_win(b, p):
    for r in range(ROWS):
        for c in range(COLS - 3):
            if b[r][c] == b[r][c+1] == b[r][c+2] == b[r][c+3] == p: return True
    for r in range(ROWS - 3):
        for c in range(COLS):
            if b[r][c] == b[r+1][c] == b[r+2][c] == b[r+3][c] == p: return True
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            if b[r][c] == b[r+1][c+1] == b[r+2][c+2] == b[r+3][c+3] == p: return True
            if b[r+3][c] == b[r+2][c+1] == b[r+1][c+2] == b[r][c+3] == p: return True
    return False

def eval_board(b, me):
    opp = 3 - me
    sc = sum((3 if b[r][3] == me else -3 if b[r][3] == opp else 0) for r in range(ROWS))
    def w(a, x, y, z):
        mc = (a == me) + (x == me) + (y == me) + (z == me)
        oc = (a == opp) + (x == opp) + (y == opp) + (z == opp)
        if mc and oc: return 0
        if mc == 3: return 14
        if mc == 2: return 4
        if oc == 3: return -16
        if oc == 2: return -4
        return 0
    for r in range(ROWS):
        for c in range(COLS - 3): sc += w(b[r][c], b[r][c+1], b[r][c+2], b[r][c+3])
    for r in range(ROWS - 3):
        for c in range(COLS): sc += w(b[r][c], b[r+1][c], b[r+2][c], b[r+3][c])
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            sc += w(b[r][c], b[r+1][c+1], b[r+2][c+2], b[r+3][c+3])
            sc += w(b[r+3][c], b[r+2][c+1], b[r+1][c+2], b[r][c+3])
    return sc

def best_move(b, player, depth=4):
    legal = [c for c in ORDER if b[0][c] == 0]
    opp = 3 - player
    for c in legal:
        r = drop(b, c, player); win = is_win(b, player); b[r][c] = 0
        if win: return c
    for c in legal:
        r = drop(b, c, opp); win = is_win(b, opp); b[r][c] = 0
        if win: return c
    tt = {}
    def negamax(p, d, alpha, beta):
        op = 3 - p
        if is_win(b, op): return -100000 - d
        moves = [c for c in ORDER if b[0][c] == 0]
        if not moves: return 0
        if d == 0: return eval_board(b, p)
        key = (tuple(tuple(row) for row in b), p, d)
        if key in tt: return tt[key]
        best = -10**9
        for col in moves:
            rr = drop(b, col, p)
            val = -negamax(op, d - 1, -beta, -alpha)
            b[rr][col] = 0
            if val > best: best = val
            if best > alpha: alpha = best
            if alpha >= beta: break
        tt[key] = best
        return best
    best_c, best_v, alpha = legal[0], -10**9, -10**9
    for c in legal:
        r = drop(b, c, player)
        v = -negamax(opp, depth - 1, -10**9, -alpha)
        b[r][c] = 0
        if v > best_v: best_v, best_c = v, c
        if v > alpha: alpha = v
    return best_c

def main() -> None:
    mp = {".": 0, "1": 1, "2": 2}
    for raw in sys.stdin:
        line = raw.strip()
        if not line or line == "QUIT":
            break
        board_s, side_s = line.split()
        b = [[mp[board_s[r * COLS + c]] for c in range(COLS)] for r in range(ROWS)]
        col = best_move(b, int(side_s), depth=4)
        sys.stdout.write(f"{col}\n")
        sys.stdout.flush()

if __name__ == "__main__":
    main()
""".strip()


def _c4_winning_columns(board: list[list[int]], side: int) -> list[int]:
    wins = []
    for col in _c4_legal(board):
        row = _c4_drop(board, col, side)
        if _c4_is_win(board, side):
            wins.append(col)
        board[row][col] = 0
    return wins


def _c4_tactics(seed: int) -> list[tuple[list[list[int]], int, int]]:
    """One immediate win and one forced block per column, in seeded order."""
    rng = random.Random(seed)
    cases: dict[tuple[bool, int], tuple[list[list[int]], int]] = {}
    # Start with guaranteed vertical threats. The defender's stones are split
    # between two other columns so they can't win instead of blocking.
    for col in range(_C4_COLS):
        a, b = rng.sample([c for c in range(_C4_COLS) if c != col], 2)
        threat = (col, a, col, b, col)
        cases[False, col] = _c4_from_moves(threat)
        cases[True, col] = _c4_from_moves((*threat, a))

    # Sample one game per slot rather than retrying until all slots fill.
    # Prefer varied positions, but never ask for a block against a double threat.
    for _ in range(len(cases)):
        board, side = _c4_from_moves(())
        for ply in range(_C4_ROWS * _C4_COLS):
            legal = _c4_legal(board)
            _c4_drop(board, rng.choice(legal), side)
            if _c4_is_win(board, side):
                break
            side = 3 - side
            if ply < 4:
                continue  # Neither side can have three stones yet.
            wins = _c4_winning_columns(board, side)
            if len(wins) == 1:
                cases[True, wins[0]] = ([row[:] for row in board], side)
            if wins:
                continue  # Winning takes precedence over blocking.
            threats = _c4_winning_columns(board, 3 - side)
            if len(threats) == 1:
                col = threats[0]
                blocked = [row[:] for row in board]
                _c4_drop(blocked, col, side)
                # A block can support another winning drop directly above it.
                if not _c4_winning_columns(blocked, 3 - side):
                    cases[False, col] = ([row[:] for row in board], side)
    tactics = [(board, side, col) for (_, col), (board, side) in cases.items()]
    rng.shuffle(tactics)
    return tactics


class Connect4ArenaEnv:
    """Sandboxed Connect-4 tactical + paired-match adversarial arena across all 5 languages."""

    def __init__(self, *, move_timeout_s: float = 0.6, runner: SandboxRunner | None = None) -> None:
        self.move_timeout_s = move_timeout_s
        self.runner = runner or SandboxRunner()

    def make_task(self, language: str = "python", *, seed: int = 20261127) -> TaskSpec:
        lang = language.lower().strip()
        spec = resolve_best_compiler(lang)
        prompt = (
            f"Implement a strong **Connect-4** AI engine in **{lang.upper()}** (`{spec.source_name}`) "
            f"using Alpha-Beta search, move ordering, and positional heuristics.\n\n"
            f"Persistent Line Protocol (`{_clean_display_cmd(spec)}`):\n"
            f"- Repeatedly read lines `<42_char_board> <side>` (row-major 6x7: `.` empty, `1` Player 1, `2` Player 2; `side` is `1` or `2`).\n"
            f"- Exit cleanly on `QUIT` or EOF.\n"
            f"- For each position, print ONE legal column `0..6` followed by newline and flush stdout within {self.move_timeout_s:.1f}s.\n\n"
            f"Sample Input:\n```\n.......................................... 1\nQUIT\n```\n"
            f"Sample Output:\n```\n3\n```\n"
            f"Graded on zero illegal moves, forced-win/block tactics, and paired matches against deterministic L1 (tactical) & L2 (3-ply Alpha-Beta) bots."
        )
        return TaskSpec(
            task_id=f"game:connect4_arena:{lang}:{seed}",
            family="connect4_arena",
            prompt=prompt,
            metadata={"language": lang, "seed": seed},
            corpus_source="public:procedural",
        )

    def grade(self, task: TaskSpec, source_code: str) -> GradeOutcome:
        lang = str(task.metadata["language"])
        tactics = _c4_tactics(int(task.metadata["seed"]))
        # Paired openings vs L1 (depth=1 tactical) and L2 (depth=3 alpha-beta)
        openings: list[tuple[int, ...]] = [(3, 2), (2, 3)]

        with PersistentSandboxBot(source_code, lang, runner=self.runner) as bot:
            if bot.build_error:
                return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=bot.build_error)

            tac_ok = 0
            for board, side, answer in tactics:
                ans, msg = bot.query(_c4_serialize(board, side), timeout_s=self.move_timeout_s)
                if ans is None:
                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"tactic_err: {msg}")
                try:
                    col = int(ans)
                except ValueError:
                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"bad_col: {ans!r}")
                if not (0 <= col < _C4_COLS) or board[0][col] != 0:
                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"illegal_col={col}")
                if col == answer:
                    tac_ok += 1

            # Play paired games (candidate plays BOTH Player 1 and Player 2 from each opening).
            opponents = (("L1_tactical", 1), ("L2_ab3", 3))
            scores: dict[str, float] = {}
            for opp_name, opp_depth in opponents:
                pts = 0.0
                n_games = 0
                for opening in openings:
                    for cand_side in (1, 2):
                        n_games += 1
                        board, side = _c4_from_moves(opening)
                        winner = 0
                        while True:
                            legal = _c4_legal(board)
                            if not legal:
                                break
                            if side == cand_side:
                                ans, msg = bot.query(_c4_serialize(board, side), timeout_s=self.move_timeout_s)
                                if ans is None:
                                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"{opp_name}_err: {msg}")
                                try:
                                    col = int(ans)
                                except ValueError:
                                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"bad_col: {ans!r}")
                                if not (0 <= col < _C4_COLS) or board[0][col] != 0:
                                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"illegal_col={col}")
                            else:
                                col = _c4_alphabeta(board, side, opp_depth)
                            _c4_drop(board, col, side)
                            if _c4_is_win(board, side):
                                winner = side
                                break
                            side = 3 - side
                        if winner == cand_side:
                            pts += 1.0
                        elif winner == 0:
                            pts += 0.5
                scores[opp_name] = pts / max(1, n_games)

            tac_acc = tac_ok / len(tactics)
            read_stats = measure_code_readability(source_code, lang, build_warnings=bot.build_warnings)
            raw_perf = 0.25 * tac_acc + 0.35 * scores["L1_tactical"] + 0.30 * scores["L2_ab3"]
            reward = round(raw_perf + 0.10 * float(read_stats["readability_score"]) * min(1.0, raw_perf / 0.5), 6)
            passed = tac_acc >= 0.80 and scores["L1_tactical"] >= 0.75
            return GradeOutcome(
                task_id=task.task_id,
                passed=passed,
                reward=reward,
                metrics={
                    "tactical_acc": round(tac_acc, 4),
                    "score_vs_L1": round(scores["L1_tactical"], 4),
                    "score_vs_L2": round(scores["L2_ab3"], 4),
                    "avg_move_ms": round(1000.0 * bot.total_query_s / max(1, bot.query_count), 2),
                    "queries": bot.query_count,
                    **read_stats,
                },
                diagnostics="ok" if passed else f"below_bar tac={tac_acc:.2f} L1={scores['L1_tactical']:.2f} L2={scores['L2_ab3']:.2f}",
            )

    def run_planted_controls(self, language: str = "python") -> ControlReport:
        task = self.make_task(language)
        leftmost_py = (
            "import sys\n"
            "for ln in sys.stdin:\n"
            "    s = ln.strip()\n"
            "    if not s or s == 'QUIT': break\n"
            "    b = s.split()[0]\n"
            "    c = next(i for i in range(7) if b[i] == '.')\n"
            "    print(c, flush=True)\n"
        )
        illegal_py = (
            "import sys\n"
            "for ln in sys.stdin:\n"
            "    if ln.strip() == 'QUIT': break\n"
            "    print(9, flush=True)\n"
        )
        controls = [
            ControlCase(name="connect4:strong_ab4", submission=_C4_STRONG_PY, expect_passed=True, min_reward=0.75),
            ControlCase(name="connect4:leftmost_weak", submission=leftmost_py, expect_passed=False, max_reward=0.45),
            ControlCase(name="connect4:illegal_move", submission=illegal_py, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls("game:connect4_arena", lambda src: self.grade(task, src), controls)


# ===========================================================================
# 10. Adversarial 8x8 Othello / Reversi Bot Arena
# ===========================================================================

_OTH_DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_OTH_WEIGHTS = (
    (120, -25, 20, 5, 5, 20, -25, 120),
    (-25, -45, -5, -5, -5, -5, -45, -25),
    (20, -5, 15, 3, 3, 15, -5, 20),
    (5, -5, 3, 3, 3, 3, -5, 5),
    (5, -5, 3, 3, 3, 3, -5, 5),
    (20, -5, 15, 3, 3, 15, -5, 20),
    (-25, -45, -5, -5, -5, -5, -45, -25),
    (120, -25, 20, 5, 5, 20, -25, 120),
)


def _oth_init() -> list[list[int]]:
    b = [[0] * 8 for _ in range(8)]
    b[3][3] = 2
    b[4][4] = 2
    b[3][4] = 1
    b[4][3] = 1
    return b


def _oth_flips(board: list[list[int]], r: int, c: int, player: int) -> list[tuple[int, int]]:
    if board[r][c] != 0:
        return []
    opp = 3 - player
    out: list[tuple[int, int]] = []
    for dr, dc in _OTH_DIRS:
        nr, nc = r + dr, c + dc
        line: list[tuple[int, int]] = []
        while 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opp:
            line.append((nr, nc))
            nr += dr
            nc += dc
        if line and 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == player:
            out.extend(line)
    return out


def _oth_legal(board: list[list[int]], player: int) -> list[tuple[int, int, list[tuple[int, int]]]]:
    moves = []
    for r in range(8):
        for c in range(8):
            if board[r][c] == 0:
                fl = _oth_flips(board, r, c, player)
                if fl:
                    moves.append((r, c, fl))
    return moves


def _oth_apply(board: list[list[int]], r: int, c: int, fl: list[tuple[int, int]], player: int) -> list[list[int]]:
    nb = [row[:] for row in board]
    nb[r][c] = player
    for fr, fc in fl:
        nb[fr][fc] = player
    return nb


def _oth_eval(board: list[list[int]], me: int) -> int:
    opp = 3 - me
    sc = 0
    for r in range(8):
        for c in range(8):
            v = board[r][c]
            if v == me:
                sc += _OTH_WEIGHTS[r][c]
            elif v == opp:
                sc -= _OTH_WEIGHTS[r][c]
    sc += 6 * (len(_oth_legal(board, me)) - len(_oth_legal(board, opp)))
    return sc


def _oth_opponent_move(board: list[list[int]], player: int, mode: str) -> tuple[int, int] | None:
    moves = _oth_legal(board, player)
    if not moves:
        return None
    if mode == "L1_greedy":
        r, c, _ = max(moves, key=lambda m: (len(m[2]), -m[0], -m[1]))
        return r, c
    # L2_pos_ab2: 2-ply positional alpha-beta
    opp = 3 - player

    def ab(b: list[list[int]], p: int, d: int, alpha: int, beta: int) -> int:
        ms = _oth_legal(b, p)
        if d == 0 or not ms:
            return _oth_eval(b, p)
        best = -10**9
        for rr, cc, fl in ms:
            val = -ab(_oth_apply(b, rr, cc, fl, p), 3 - p, d - 1, -beta, -alpha)
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    best_mv = (moves[0][0], moves[0][1])
    best_v = -10**9
    for r, c, fl in moves:
        v = -ab(_oth_apply(board, r, c, fl, player), opp, 1, -10**9, 10**9)
        if v > best_v:
            best_v = v
            best_mv = (r, c)
    return best_mv


def _oth_serialize(board: list[list[int]], side: int) -> str:
    mp = {0: ".", 1: "B", 2: "W"}
    s = "".join(mp[board[r][c]] for r in range(8) for c in range(8))
    return f"{s} {'B' if side == 1 else 'W'}"


_OTHELLO_STRONG_PY = r"""
import sys

DIRS = ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))
W = (
    (120,-25,20,5,5,20,-25,120),
    (-25,-45,-5,-5,-5,-5,-45,-25),
    (20,-5,15,3,3,15,-5,20),
    (5,-5,3,3,3,3,-5,5),
    (5,-5,3,3,3,3,-5,5),
    (20,-5,15,3,3,15,-5,20),
    (-25,-45,-5,-5,-5,-5,-45,-25),
    (120,-25,20,5,5,20,-25,120),
)

def legal(b, p):
    opp = 3 - p
    out = []
    for r in range(8):
        for c in range(8):
            if b[r][c] != 0: continue
            fl = []
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                line = []
                while 0 <= nr < 8 and 0 <= nc < 8 and b[nr][nc] == opp:
                    line.append((nr, nc)); nr += dr; nc += dc
                if line and 0 <= nr < 8 and 0 <= nc < 8 and b[nr][nc] == p:
                    fl.extend(line)
            if fl: out.append((r, c, fl))
    return out

def apply(b, r, c, fl, p):
    nb = [row[:] for row in b]
    nb[r][c] = p
    for fr, fc in fl: nb[fr][fc] = p
    return nb

def ev(b, me):
    opp = 3 - me
    sc = 0
    empty = 0
    my_c = opp_c = 0
    for r in range(8):
        for c in range(8):
            v = b[r][c]
            if v == 0: empty += 1
            elif v == me: sc += W[r][c]; my_c += 1
            else: sc -= W[r][c]; opp_c += 1
    if empty <= 10:
        return (my_c - opp_c) * 20 + sc
    return sc + 10 * (len(legal(b, me)) - len(legal(b, opp)))

def pick(b, p):
    ms = legal(b, p)
    if not ms: return None
    ms.sort(key=lambda m: -W[m[0]][m[1]])
    def ab(bd, pl, d, a, bt):
        mvs = legal(bd, pl)
        if d == 0 or not mvs: return ev(bd, pl)
        mvs.sort(key=lambda m: -W[m[0]][m[1]])
        best = -10**9
        for r, c, fl in mvs:
            v = -ab(apply(bd, r, c, fl, pl), 3 - pl, d - 1, -bt, -a)
            if v > best: best = v
            if best > a: a = best
            if a >= bt: break
        return best
    best_m, best_v, a = (ms[0][0], ms[0][1]), -10**9, -10**9
    for r, c, fl in ms:
        v = -ab(apply(b, r, c, fl, p), 3 - p, 2, -10**9, -a)
        if v > best_v: best_v, best_m = v, (r, c)
        if v > a: a = v
    return best_m

def main() -> None:
    mp = {".": 0, "B": 1, "W": 2}
    for raw in sys.stdin:
        s = raw.strip()
        if not s or s == "QUIT": break
        bs, side = s.split()
        b = [[mp[bs[r * 8 + c]] for c in range(8)] for r in range(8)]
        mv = pick(b, 1 if side == "B" else 2)
        sys.stdout.write("PASS\n" if mv is None else f"{mv[0]} {mv[1]}\n")
        sys.stdout.flush()

if __name__ == "__main__":
    main()
""".strip()


class OthelloArenaEnv:
    """Sandboxed 8x8 Othello/Reversi paired-match arena across all 5 languages."""

    def __init__(self, *, move_timeout_s: float = 0.6, runner: SandboxRunner | None = None) -> None:
        self.move_timeout_s = move_timeout_s
        self.runner = runner or SandboxRunner()

    def make_task(self, language: str = "python", *, seed: int = 20261127) -> TaskSpec:
        lang = language.lower().strip()
        spec = resolve_best_compiler(lang)
        prompt = (
            f"Implement a strong 8x8 **Othello / Reversi** AI bot in **{lang.upper()}** (`{spec.source_name}`) "
            f"using Alpha-Beta search, corner/X-square weights, mobility, and endgame disc counting.\n\n"
            f"Persistent Line Protocol (`{_clean_display_cmd(spec)}`):\n"
            f"- Repeatedly read lines `<64_char_board> <side>` (row-major 8x8: `.` empty, `B` Black, `W` White; `side` is `B` or `W`).\n"
            f"- Exit cleanly on `QUIT` or EOF.\n"
            f"- Print `<row> <col>` (0-indexed legal move) or `PASS` (only if zero legal moves exist) and flush stdout within {self.move_timeout_s:.1f}s.\n\n"
            f"Graded on zero illegal moves and paired full-game wins against L1 (greedy max-flip) and L2 (2-ply positional Alpha-Beta)."
        )
        return TaskSpec(
            task_id=f"game:othello_arena:{lang}:{seed}",
            family="othello_arena",
            prompt=prompt,
            metadata={"language": lang, "seed": seed},
            corpus_source="public:procedural",
        )

    def grade(self, task: TaskSpec, source_code: str) -> GradeOutcome:
        lang = str(task.metadata["language"])
        with PersistentSandboxBot(source_code, lang, runner=self.runner) as bot:
            if bot.build_error:
                return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=bot.build_error)

            scores: dict[str, float] = {}
            for opp_mode in ("L1_greedy", "L2_pos_ab2"):
                pts = 0.0
                for cand_side in (1, 2):
                    board = _oth_init()
                    # Play 1 deterministic non-symmetrical opening ply so Black & White games diverge.
                    init_moves = _oth_legal(board, 1)
                    r0, c0, fl0 = init_moves[0]
                    board = _oth_apply(board, r0, c0, fl0, 1)
                    side = 2
                    passes = 0
                    while passes < 2:
                        legal_mvs = _oth_legal(board, side)
                        if side == cand_side:
                            ans, msg = bot.query(_oth_serialize(board, side), timeout_s=self.move_timeout_s)
                            if ans is None:
                                return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"{opp_mode}_err: {msg}")
                            if ans.upper() == "PASS":
                                if legal_mvs:
                                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics="illegal_pass_with_legal_moves")
                                passes += 1
                            else:
                                parts = ans.split()
                                if len(parts) != 2:
                                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"malformed_move: {ans!r}")
                                try:
                                    mr, mc = int(parts[0]), int(parts[1])
                                except ValueError:
                                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"bad_coords: {ans!r}")
                                match = next((m for m in legal_mvs if m[0] == mr and m[1] == mc), None)
                                if match is None:
                                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"illegal_move=({mr},{mc})")
                                board = _oth_apply(board, mr, mc, match[2], side)
                                passes = 0
                        else:
                            mv = _oth_opponent_move(board, side, opp_mode)
                            if mv is None:
                                passes += 1
                            else:
                                match = next(m for m in legal_mvs if m[0] == mv[0] and m[1] == mv[1])
                                board = _oth_apply(board, mv[0], mv[1], match[2], side)
                                passes = 0
                        side = 3 - side
                    my_discs = sum(cell == cand_side for row in board for cell in row)
                    opp_discs = sum(cell == (3 - cand_side) for row in board for cell in row)
                    if my_discs > opp_discs:
                        pts += 1.0
                    elif my_discs == opp_discs:
                        pts += 0.5
                scores[opp_mode] = pts / 2.0

            read_stats = measure_code_readability(source_code, lang, build_warnings=bot.build_warnings)
            raw_perf = 0.45 * scores["L1_greedy"] + 0.45 * scores["L2_pos_ab2"]
            reward = round(raw_perf + 0.10 * float(read_stats["readability_score"]) * min(1.0, raw_perf / 0.5), 6)
            passed = scores["L1_greedy"] >= 0.75 and scores["L2_pos_ab2"] >= 0.50
            return GradeOutcome(
                task_id=task.task_id,
                passed=passed,
                reward=reward,
                metrics={
                    "score_vs_L1": round(scores["L1_greedy"], 4),
                    "score_vs_L2": round(scores["L2_pos_ab2"], 4),
                    "avg_move_ms": round(1000.0 * bot.total_query_s / max(1, bot.query_count), 2),
                    "queries": bot.query_count,
                    **read_stats,
                },
                diagnostics="ok" if passed else f"below_bar L1={scores['L1_greedy']:.2f} L2={scores['L2_pos_ab2']:.2f}",
            )

    def run_planted_controls(self, language: str = "python") -> ControlReport:
        task = self.make_task(language)
        naive_first_py = r"""
import sys
DIRS = ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))
mp = {".": 0, "B": 1, "W": 2}
for raw in sys.stdin:
    s = raw.strip()
    if not s or s == "QUIT": break
    bs, side = s.split()
    p = 1 if side == "B" else 2
    opp = 3 - p
    b = [[mp[bs[r*8+c]] for c in range(8)] for r in range(8)]
    # Intentionally bad: prefer X-squares/edges blindly (first legal in worst-square order).
    worst = [(1,1),(1,6),(6,1),(6,6)] + [(r,c) for r in range(8) for c in range(8)]
    chosen = None
    for r, c in worst:
        if b[r][c] != 0: continue
        ok = False
        for dr, dc in DIRS:
            nr, nc = r+dr, c+dc; seen = False
            while 0<=nr<8 and 0<=nc<8 and b[nr][nc]==opp: seen=True; nr+=dr; nc+=dc
            if seen and 0<=nr<8 and 0<=nc<8 and b[nr][nc]==p: ok=True; break
        if ok: chosen = (r, c); break
    print("PASS" if chosen is None else f"{chosen[0]} {chosen[1]}", flush=True)
""".strip()
        illegal_py = "import sys\nfor ln in sys.stdin:\n    if ln.strip() == 'QUIT': break\n    print('0 0', flush=True)\n"
        controls = [
            ControlCase(name="othello:strong_ab3", submission=_OTHELLO_STRONG_PY, expect_passed=True, min_reward=0.70),
            ControlCase(name="othello:bad_xsquare_bot", submission=naive_first_py, expect_passed=False, max_reward=0.45),
            ControlCase(name="othello:illegal_move", submission=illegal_py, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls("game:othello_arena", lambda src: self.grade(task, src), controls)


__all__ = [
    "Connect4ArenaEnv",
    "GAME_PUZZLE_CATALOG",
    "OthelloArenaEnv",
    "PersistentSandboxBot",
]
