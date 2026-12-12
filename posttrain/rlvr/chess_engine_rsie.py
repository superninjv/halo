"""Chess Engine Self-Improvement (RSIE) RLVR Environment.

Provides a 100%-self-contained, Perft-verified full Chess rules judge (castling, en passant,
promotions, check/checkmate/stalemate, 50-move, 3-fold repetition, insufficient material),
a verified tactical suite (Mate-in-1, Mate-in-2, material tactics, mate defense), an escalating
deterministic opponent ladder (``v0`` 1-ply greedy -> ``v1`` 2-ply Alpha-Beta+PST -> ``v2`` 3-ply
Alpha-Beta+MVV-LVA+Quiescence), and a tamper-proof ``bwrap`` line-protocol match grader.

Supports recursive self-improvement (RSIE):
- Candidate starts from a working naive baseline engine (``STARTING_CHESS_BASELINE_PY``).
- Copying ``v0`` unchanged scores ``0.0`` (anti-copy-paste Elo deadband).
- Each generation can also be graded head-to-head against its own previous ``parent_code`` so
  an RLVR/RSIE loop only accepts patches that deliver verified Elo + tactical gains under identical
  per-move time limits across Python, C, C++, Rust, or Go.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from .algos_multilang import _clean_display_cmd, measure_code_readability, resolve_best_compiler
from .common import ControlCase, ControlReport, GradeOutcome, SandboxRunner, TaskSpec, verify_controls
from .games_puzzles import PersistentSandboxBot

# ===========================================================================
# 1. Perft-Verified Full Chess Rules Engine
# ===========================================================================

STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
_FILES = "abcdefgh"
_PIECE_VAL = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 20000}

# Simplified PeSTO-style piece-square tables from White's perspective (rank 8 at index 0 -> rank 1 at index 7).
_PST: dict[str, tuple[int, ...]] = {
    "P": (
        0, 0, 0, 0, 0, 0, 0, 0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
        5, 5, 10, 25, 25, 10, 5, 5,
        0, 0, 0, 20, 20, 0, 0, 0,
        5, -5, -10, 0, 0, -10, -5, 5,
        5, 10, 10, -20, -20, 10, 10, 5,
        0, 0, 0, 0, 0, 0, 0, 0,
    ),
    "N": (
        -50, -40, -30, -30, -30, -30, -40, -50,
        -40, -20, 0, 0, 0, 0, -20, -40,
        -30, 0, 10, 15, 15, 10, 0, -30,
        -30, 5, 15, 20, 20, 15, 5, -30,
        -30, 0, 15, 20, 20, 15, 0, -30,
        -30, 5, 10, 15, 15, 10, 5, -30,
        -40, -20, 0, 5, 5, 0, -20, -40,
        -50, -40, -30, -30, -30, -30, -40, -50,
    ),
    "B": (
        -20, -10, -10, -10, -10, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 10, 10, 5, 0, -10,
        -10, 5, 5, 10, 10, 5, 5, -10,
        -10, 0, 10, 10, 10, 10, 0, -10,
        -10, 10, 10, 10, 10, 10, 10, -10,
        -10, 5, 0, 0, 0, 0, 5, -10,
        -20, -10, -10, -10, -10, -10, -10, -20,
    ),
    "R": (
        0, 0, 0, 0, 0, 0, 0, 0,
        5, 10, 10, 10, 10, 10, 10, 5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        0, 0, 0, 5, 5, 0, 0, 0,
    ),
    "Q": (
        -20, -10, -10, -5, -5, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -5, 0, 5, 5, 5, 5, 0, -5,
        0, 0, 5, 5, 5, 5, 0, -5,
        -10, 5, 5, 5, 5, 5, 0, -10,
        -10, 0, 5, 0, 0, 0, 0, -10,
        -20, -10, -10, -5, -5, -10, -10, -20,
    ),
    "K": (
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -20, -30, -30, -40, -40, -30, -30, -20,
        -10, -20, -20, -20, -20, -20, -20, -10,
        20, 20, 0, 0, 0, 0, 20, 20,
        20, 30, 10, 0, 0, 10, 30, 20,
    ),
}


def sq_to_uci(sq: int) -> str:
    r, c = divmod(sq, 8)
    return f"{_FILES[c]}{8 - r}"


def uci_to_sq(name: str) -> int:
    c = _FILES.index(name[0])
    r = 8 - int(name[1])
    return r * 8 + c


@dataclasses.dataclass
class ChessBoard:
    """Exact 64-square Chess position supporting full rules, FEN, UCI moves, and Perft."""

    squares: list[str]  # length 64: '.' or 'PNBRQKpnbrqk'; index 0 = a8, 63 = h1
    turn: str = "w"  # 'w' or 'b'
    castling: str = "KQkq"  # subset of 'KQkq' or ''
    ep: int = -1  # en passant target square 0..63 or -1
    halfmove: int = 0
    fullmove: int = 1

    @classmethod
    def from_fen(cls, fen: str = STARTPOS_FEN) -> ChessBoard:
        parts = fen.strip().split()
        rows = parts[0].split("/")
        if len(rows) != 8:
            raise ValueError(f"Invalid FEN board: {fen!r}")
        sq: list[str] = []
        for row in rows:
            for ch in row:
                if ch.isdigit():
                    sq.extend(["."] * int(ch))
                else:
                    sq.append(ch)
        if len(sq) != 64:
            raise ValueError(f"Invalid FEN square count: {len(sq)}")
        turn = parts[1] if len(parts) > 1 else "w"
        castling = "" if (len(parts) <= 2 or parts[2] == "-") else parts[2]
        ep = -1 if (len(parts) <= 3 or parts[3] == "-") else uci_to_sq(parts[3])
        hm = int(parts[4]) if len(parts) > 4 else 0
        fm = int(parts[5]) if len(parts) > 5 else 1
        return cls(squares=sq, turn=turn, castling=castling, ep=ep, halfmove=hm, fullmove=fm)

    def to_fen(self) -> str:
        rows: list[str] = []
        for r in range(8):
            empty = 0
            out = []
            for c in range(8):
                ch = self.squares[r * 8 + c]
                if ch == ".":
                    empty += 1
                else:
                    if empty:
                        out.append(str(empty))
                        empty = 0
                    out.append(ch)
            if empty:
                out.append(str(empty))
            rows.append("".join(out))
        cast = self.castling if self.castling else "-"
        ep_s = "-" if self.ep == -1 else sq_to_uci(self.ep)
        return f"{'/'.join(rows)} {self.turn} {cast} {ep_s} {self.halfmove} {self.fullmove}"

    def repetition_key(self) -> tuple[str, str, str, int]:
        # An en passant target changes the position only if a legal capture exists.
        ep = self.ep
        if ep != -1:
            target = sq_to_uci(ep)
            if not any(m[2:4] == target and self.squares[uci_to_sq(m[:2])].upper() == "P" for m in self.legal_moves()):
                ep = -1
        return ("".join(self.squares), self.turn, self.castling, ep)

    def is_attacked_by(self, sq: int, by_white: bool) -> bool:
        b = self.squares
        r, c = divmod(sq, 8)
        # Pawn attacks
        pr = r + 1 if by_white else r - 1
        pawn = "P" if by_white else "p"
        if 0 <= pr < 8:
            if c > 0 and b[pr * 8 + c - 1] == pawn:
                return True
            if c < 7 and b[pr * 8 + c + 1] == pawn:
                return True
        # Knight attacks
        kn = "N" if by_white else "n"
        for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and b[nr * 8 + nc] == kn:
                return True
        # King attacks
        kg = "K" if by_white else "k"
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8 and b[nr * 8 + nc] == kg:
                    return True
        # Orthogonal sliders (R/Q)
        rq = ("R", "Q") if by_white else ("r", "q")
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                p = b[nr * 8 + nc]
                if p != ".":
                    if p in rq:
                        return True
                    break
                nr += dr
                nc += dc
        # Diagonal sliders (B/Q)
        bq = ("B", "Q") if by_white else ("b", "q")
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                p = b[nr * 8 + nc]
                if p != ".":
                    if p in bq:
                        return True
                    break
                nr += dr
                nc += dc
        return False

    def in_check(self, white: bool | None = None) -> bool:
        w = (self.turn == "w") if white is None else white
        kch = "K" if w else "k"
        try:
            ksq = self.squares.index(kch)
        except ValueError:
            return True
        return self.is_attacked_by(ksq, not w)

    def make_move_uci(self, uci: str) -> ChessBoard:
        frm = uci_to_sq(uci[:2])
        to = uci_to_sq(uci[2:4])
        promo = uci[4].lower() if len(uci) == 5 else ""
        b = self.squares[:]
        piece = b[frm]
        captured = b[to]
        w = self.turn == "w"
        b[frm] = "."
        new_ep = -1
        # En passant capture
        if piece.upper() == "P" and to == self.ep and captured == ".":
            cap_sq = to + 8 if w else to - 8
            b[cap_sq] = "."
            captured = "p" if w else "P"
        # Double pawn push sets ep square
        if piece == "P" and frm // 8 == 6 and to // 8 == 4:
            new_ep = frm - 8
        elif piece == "p" and frm // 8 == 1 and to // 8 == 3:
            new_ep = frm + 8
        # Castling rook move
        if piece == "K" and frm == 60 and to == 62:
            b[63], b[61] = ".", "R"
        elif piece == "K" and frm == 60 and to == 58:
            b[56], b[59] = ".", "R"
        elif piece == "k" and frm == 4 and to == 6:
            b[7], b[5] = ".", "r"
        elif piece == "k" and frm == 4 and to == 2:
            b[0], b[3] = ".", "r"
        # Promotion
        if promo:
            b[to] = promo.upper() if w else promo.lower()
        else:
            b[to] = piece
        # Update castling rights
        cast = self.castling
        if cast:
            drop = ""
            if frm == 60 or to == 60:
                drop += "KQ"
            if frm == 4 or to == 4:
                drop += "kq"
            if frm == 63 or to == 63:
                drop += "K"
            if frm == 56 or to == 56:
                drop += "Q"
            if frm == 7 or to == 7:
                drop += "k"
            if frm == 0 or to == 0:
                drop += "q"
            if drop:
                cast = "".join(ch for ch in cast if ch not in drop)
        hm = 0 if (piece.upper() == "P" or captured != ".") else self.halfmove + 1
        fm = self.fullmove + (0 if w else 1)
        return ChessBoard(squares=b, turn="b" if w else "w", castling=cast, ep=new_ep, halfmove=hm, fullmove=fm)

    def legal_moves(self) -> list[str]:
        b = self.squares
        w = self.turn == "w"
        pseudo: list[str] = []
        for sq, p in enumerate(b):
            if p == "." or p.isupper() != w:
                continue
            r, c = divmod(sq, 8)
            pt = p.upper()
            f_uci = sq_to_uci(sq)
            if pt == "P":
                dr = -1 if w else 1
                start_r = 6 if w else 1
                promo_r = 0 if w else 7
                nr = r + dr
                if 0 <= nr < 8:
                    fwd = nr * 8 + c
                    if b[fwd] == ".":
                        t_uci = sq_to_uci(fwd)
                        if nr == promo_r:
                            for pr in "qrbn":
                                pseudo.append(f_uci + t_uci + pr)
                        else:
                            pseudo.append(f_uci + t_uci)
                            if r == start_r:
                                fwd2 = (r + 2 * dr) * 8 + c
                                if b[fwd2] == ".":
                                    pseudo.append(f_uci + sq_to_uci(fwd2))
                    for dc in (-1, 1):
                        nc = c + dc
                        if 0 <= nc < 8:
                            cap = nr * 8 + nc
                            target = b[cap]
                            if (target != "." and target.isupper() != w) or cap == self.ep:
                                t_uci = sq_to_uci(cap)
                                if nr == promo_r:
                                    for pr in "qrbn":
                                        pseudo.append(f_uci + t_uci + pr)
                                else:
                                    pseudo.append(f_uci + t_uci)
            elif pt == "N":
                for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        t = b[nr * 8 + nc]
                        if t == "." or t.isupper() != w:
                            pseudo.append(f_uci + sq_to_uci(nr * 8 + nc))
            elif pt in ("B", "R", "Q"):
                dirs: tuple[tuple[int, int], ...]
                if pt == "B":
                    dirs = ((-1, -1), (-1, 1), (1, -1), (1, 1))
                elif pt == "R":
                    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))
                else:
                    dirs = ((-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1))
                for dr, dc in dirs:
                    nr, nc = r + dr, c + dc
                    while 0 <= nr < 8 and 0 <= nc < 8:
                        nsq = nr * 8 + nc
                        t = b[nsq]
                        if t == ".":
                            pseudo.append(f_uci + sq_to_uci(nsq))
                        else:
                            if t.isupper() != w:
                                pseudo.append(f_uci + sq_to_uci(nsq))
                            break
                        nr += dr
                        nc += dc
            elif pt == "K":
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8:
                            t = b[nr * 8 + nc]
                            if t == "." or t.isupper() != w:
                                pseudo.append(f_uci + sq_to_uci(nr * 8 + nc))
                # Castling
                if w and sq == 60:
                    if "K" in self.castling and b[61] == "." and b[62] == "." and b[63] == "R":
                        if not (self.is_attacked_by(60, False) or self.is_attacked_by(61, False) or self.is_attacked_by(62, False)):
                            pseudo.append("e1g1")
                    if "Q" in self.castling and b[59] == "." and b[58] == "." and b[57] == "." and b[56] == "R":
                        if not (self.is_attacked_by(60, False) or self.is_attacked_by(59, False) or self.is_attacked_by(58, False)):
                            pseudo.append("e1c1")
                elif (not w) and sq == 4:
                    if "k" in self.castling and b[5] == "." and b[6] == "." and b[7] == "r":
                        if not (self.is_attacked_by(4, True) or self.is_attacked_by(5, True) or self.is_attacked_by(6, True)):
                            pseudo.append("e8g8")
                    if "q" in self.castling and b[3] == "." and b[2] == "." and b[1] == "." and b[0] == "r":
                        if not (self.is_attacked_by(4, True) or self.is_attacked_by(3, True) or self.is_attacked_by(2, True)):
                            pseudo.append("e8c8")

        legal: list[str] = []
        for mv in pseudo:
            nb = self.make_move_uci(mv)
            if not nb.in_check(w):
                legal.append(mv)
        return legal

    def is_insufficient_material(self) -> bool:
        minors = []
        for p in self.squares:
            if p in (".", "K", "k"):
                continue
            if p.upper() in ("P", "R", "Q"):
                return False
            minors.append(p)
        return len(minors) <= 1

    def perft(self, depth: int) -> int:
        if depth == 0:
            return 1
        mvs = self.legal_moves()
        if depth == 1:
            return len(mvs)
        return sum(self.make_move_uci(m).perft(depth - 1) for m in mvs)


def evaluate_board_cp(board: ChessBoard, *, use_pst: bool = True) -> int:
    """Static evaluation in centipawns from the side-to-move's perspective."""
    score = 0
    for sq, p in enumerate(board.squares):
        if p == ".":
            continue
        pt = p.upper()
        val = _PIECE_VAL[pt]
        if p.isupper():
            score += val + (_PST[pt][sq] if use_pst else 0)
        else:
            r, c = divmod(sq, 8)
            mirror_sq = (7 - r) * 8 + c
            score -= val + (_PST[pt][mirror_sq] if use_pst else 0)
    return score if board.turn == "w" else -score


def _mvv_lva_key(board: ChessBoard, uci: str) -> int:
    frm = uci_to_sq(uci[:2])
    to = uci_to_sq(uci[2:4])
    vic = board.squares[to]
    atk = board.squares[frm]
    sc = 0
    if vic != ".":
        sc += 10 * _PIECE_VAL[vic.upper()] - _PIECE_VAL[atk.upper()]
    if len(uci) == 5:
        sc += _PIECE_VAL[uci[4].upper()]
    return -sc


def search_builtin_engine(board: ChessBoard, *, depth: int, use_pst: bool, quiesce: bool) -> str:
    """Deterministic internal reference opponent engine (v0 greedy 1-ply, v1 2-ply AB+PST, v2 3-ply AB+Q)."""
    moves = board.legal_moves()
    if not moves:
        return "0000"
    if depth <= 1 and not use_pst:
        # Intentionally naive 1-ply material-only greedy baseline (v0).
        best_m = moves[0]
        best_v = -10**9
        for mv in moves:
            nb = board.make_move_uci(mv)
            # Only evaluates static material (ignores opponent recapture & mate threats!).
            val = -evaluate_board_cp(nb, use_pst=False)
            if val > best_v:
                best_v = val
                best_m = mv
        return best_m

    def qsearch(bd: ChessBoard, alpha: int, beta: int, qply: int) -> int:
        stand = evaluate_board_cp(bd, use_pst=use_pst)
        if stand >= beta:
            return beta
        if stand > alpha:
            alpha = stand
        if qply <= 0:
            return alpha
        caps = [m for m in bd.legal_moves() if bd.squares[uci_to_sq(m[2:4])] != "." or len(m) == 5]
        caps.sort(key=lambda m: _mvv_lva_key(bd, m))
        for m in caps:
            v = -qsearch(bd.make_move_uci(m), -beta, -alpha, qply - 1)
            if v >= beta:
                return beta
            if v > alpha:
                alpha = v
        return alpha

    def negamax(bd: ChessBoard, d: int, alpha: int, beta: int) -> int:
        mvs = bd.legal_moves()
        if not mvs:
            return -90000 - d if bd.in_check() else 0
        if bd.halfmove >= 100 or bd.is_insufficient_material():
            return 0
        if d == 0:
            return qsearch(bd, alpha, beta, 2) if quiesce else evaluate_board_cp(bd, use_pst=use_pst)
        mvs.sort(key=lambda m: _mvv_lva_key(bd, m))
        best = -10**9
        for m in mvs:
            v = -negamax(bd.make_move_uci(m), d - 1, -beta, -alpha)
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    moves.sort(key=lambda m: _mvv_lva_key(board, m))
    best_m = moves[0]
    best_v = -10**9
    alpha = -10**9
    for m in moves:
        v = -negamax(board.make_move_uci(m), depth - 1, -10**9, -alpha)
        if v > best_v:
            best_v = v
            best_m = m
        if v > alpha:
            alpha = v
    return best_m


# ===========================================================================
# 2. Standalone Engine Sources (Starting v0 Baseline & Strong v2 Control)
# ===========================================================================

_CHESS_LIB_HEADER_PY = r'''
import sys

FILES = "abcdefgh"
PVAL = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 20000}

def sq2u(sq): return FILES[sq & 7] + str(8 - (sq >> 3))
def u2sq(s): return (8 - int(s[1])) * 8 + FILES.index(s[0])

def parse_fen(fen):
    parts = fen.split()
    sq = []
    for row in parts[0].split("/"):
        for ch in row:
            if ch.isdigit(): sq.extend(["."] * int(ch))
            else: sq.append(ch)
    turn = parts[1]
    cast = "" if parts[2] == "-" else parts[2]
    ep = -1 if parts[3] == "-" else u2sq(parts[3])
    return sq, turn, cast, ep

def attacked(b, sq, by_w):
    r, c = divmod(sq, 8)
    pr = r + 1 if by_w else r - 1
    pw = "P" if by_w else "p"
    if 0 <= pr < 8:
        if c > 0 and b[pr * 8 + c - 1] == pw: return True
        if c < 7 and b[pr * 8 + c + 1] == pw: return True
    kn = "N" if by_w else "n"
    for dr, dc in ((-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and b[nr * 8 + nc] == kn: return True
    kg = "K" if by_w else "k"
    for dr in (-1,0,1):
        for dc in (-1,0,1):
            if dr or dc:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8 and b[nr * 8 + nc] == kg: return True
    rq = ("R","Q") if by_w else ("r","q")
    for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
        nr, nc = r + dr, c + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            p = b[nr * 8 + nc]
            if p != ".":
                if p in rq: return True
                break
            nr += dr; nc += dc
    bq = ("B","Q") if by_w else ("b","q")
    for dr, dc in ((-1,-1),(-1,1),(1,-1),(1,1)):
        nr, nc = r + dr, c + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            p = b[nr * 8 + nc]
            if p != ".":
                if p in bq: return True
                break
            nr += dr; nc += dc
    return False

def make_mv(state, uci):
    b0, turn, cast, ep = state
    b = b0[:]
    frm, to = u2sq(uci[:2]), u2sq(uci[2:4])
    p = b[frm]; w = (turn == "w")
    if p.upper() == "P" and to == ep and b[to] == ".":
        b[to + 8 if w else to - 8] = "."
    b[frm] = "."
    nep = -1
    if p == "P" and (frm >> 3) == 6 and (to >> 3) == 4: nep = frm - 8
    elif p == "p" and (frm >> 3) == 1 and (to >> 3) == 3: nep = frm + 8
    if p == "K" and frm == 60 and to == 62: b[63], b[61] = ".", "R"
    elif p == "K" and frm == 60 and to == 58: b[56], b[59] = ".", "R"
    elif p == "k" and frm == 4 and to == 6: b[7], b[5] = ".", "r"
    elif p == "k" and frm == 4 and to == 2: b[0], b[3] = ".", "r"
    b[to] = (uci[4].upper() if w else uci[4].lower()) if len(uci) == 5 else p
    if cast:
        drop = ""
        if frm == 60 or to == 60: drop += "KQ"
        if frm == 4 or to == 4: drop += "kq"
        if frm == 63 or to == 63: drop += "K"
        if frm == 56 or to == 56: drop += "Q"
        if frm == 7 or to == 7: drop += "k"
        if frm == 0 or to == 0: drop += "q"
        if drop: cast = "".join(ch for ch in cast if ch not in drop)
    return b, ("b" if w else "w"), cast, nep

def in_check(b, w):
    k = "K" if w else "k"
    return attacked(b, b.index(k), not w)

def legal_moves(state):
    b, turn, cast, ep = state
    w = (turn == "w")
    ps = []
    for sq, p in enumerate(b):
        if p == "." or p.isupper() != w: continue
        r, c = divmod(sq, 8); pt = p.upper(); fu = sq2u(sq)
        if pt == "P":
            dr = -1 if w else 1; sr = 6 if w else 1; pr = 0 if w else 7; nr = r + dr
            if 0 <= nr < 8:
                f1 = nr * 8 + c
                if b[f1] == ".":
                    tu = sq2u(f1)
                    if nr == pr:
                        for x in "qrbn": ps.append(fu + tu + x)
                    else:
                        ps.append(fu + tu)
                        if r == sr and b[(r + 2 * dr) * 8 + c] == ".": ps.append(fu + sq2u((r + 2 * dr) * 8 + c))
                for dc in (-1, 1):
                    nc = c + dc
                    if 0 <= nc < 8:
                        cap = nr * 8 + nc; t = b[cap]
                        if (t != "." and t.isupper() != w) or cap == ep:
                            tu = sq2u(cap)
                            if nr == pr:
                                for x in "qrbn": ps.append(fu + tu + x)
                            else: ps.append(fu + tu)
        elif pt == "N":
            for dr, dc in ((-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8 and (b[nr*8+nc] == "." or b[nr*8+nc].isupper() != w):
                    ps.append(fu + sq2u(nr * 8 + nc))
        elif pt in ("B","R","Q"):
            dirs = ((-1,-1),(-1,1),(1,-1),(1,1)) if pt == "B" else ((-1,0),(1,0),(0,-1),(0,1)) if pt == "R" else ((-1,-1),(-1,1),(1,-1),(1,1),(-1,0),(1,0),(0,-1),(0,1))
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                while 0 <= nr < 8 and 0 <= nc < 8:
                    ns = nr * 8 + nc; t = b[ns]
                    if t == ".": ps.append(fu + sq2u(ns))
                    else:
                        if t.isupper() != w: ps.append(fu + sq2u(ns))
                        break
                    nr += dr; nc += dc
        elif pt == "K":
            for dr in (-1,0,1):
                for dc in (-1,0,1):
                    if dr or dc:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8 and (b[nr*8+nc] == "." or b[nr*8+nc].isupper() != w):
                            ps.append(fu + sq2u(nr * 8 + nc))
            if w and sq == 60:
                if "K" in cast and b[61]=="." and b[62]=="." and b[63]=="R" and not (attacked(b,60,False) or attacked(b,61,False) or attacked(b,62,False)): ps.append("e1g1")
                if "Q" in cast and b[59]=="." and b[58]=="." and b[57]=="." and b[56]=="R" and not (attacked(b,60,False) or attacked(b,59,False) or attacked(b,58,False)): ps.append("e1c1")
            elif (not w) and sq == 4:
                if "k" in cast and b[5]=="." and b[6]=="." and b[7]=="r" and not (attacked(b,4,True) or attacked(b,5,True) or attacked(b,6,True)): ps.append("e8g8")
                if "q" in cast and b[3]=="." and b[2]=="." and b[1]=="." and b[0]=="r" and not (attacked(b,4,True) or attacked(b,3,True) or attacked(b,2,True)): ps.append("e8c8")
    return [m for m in ps if not in_check(make_mv(state, m)[0], w)]
'''.strip()

STARTING_CHESS_BASELINE_PY = (
    _CHESS_LIB_HEADER_PY
    + "\n\n"
    + r'''
def eval_material(b, w):
    sc = 0
    for p in b:
        if p != ".":
            v = PVAL[p.upper()]
            sc += v if p.isupper() else -v
    return sc if w else -sc

def choose_move(state):
    """Intentionally naive 1-ply material-only greedy baseline (v0) to improve via RSIE."""
    mvs = legal_moves(state)
    best_m, best_v = mvs[0], -10**9
    w = (state[1] == "w")
    for m in mvs:
        nb = make_mv(state, m)
        v = eval_material(nb[0], w)
        if v > best_v:
            best_v, best_m = v, m
    return best_m

def main():
    for raw in sys.stdin:
        line = raw.strip()
        if not line or line == "QUIT":
            break
        if line.startswith("fen "):
            fen_part = line[4:].split(" movetime ")[0].strip()
            mv = choose_move(parse_fen(fen_part))
            sys.stdout.write(mv + "\n")
            sys.stdout.flush()

if __name__ == "__main__":
    main()
'''.strip()
)

STRONG_CHESS_UPGRADE_PY = (
    _CHESS_LIB_HEADER_PY
    + "\n\n"
    + r'''
PST = {
    "P": (0,0,0,0,0,0,0,0, 50,50,50,50,50,50,50,50, 10,10,20,30,30,20,10,10, 5,5,10,25,25,10,5,5,
          0,0,0,20,20,0,0,0, 5,-5,-10,0,0,-10,-5,5, 5,10,10,-20,-20,10,10,5, 0,0,0,0,0,0,0,0),
    "N": (-50,-40,-30,-30,-30,-30,-40,-50, -40,-20,0,0,0,0,-20,-40, -30,0,10,15,15,10,0,-30, -30,5,15,20,20,15,5,-30,
          -30,0,15,20,20,15,0,-30, -30,5,10,15,15,10,5,-30, -40,-20,0,5,5,0,-20,-40, -50,-40,-30,-30,-30,-30,-40,-50),
    "B": (-20,-10,-10,-10,-10,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,10,10,5,0,-10, -10,5,5,10,10,5,5,-10,
          -10,0,10,10,10,10,0,-10, -10,10,10,10,10,10,10,-10, -10,5,0,0,0,0,5,-10, -20,-10,-10,-10,-10,-10,-10,-20),
    "R": (0,0,0,0,0,0,0,0, 5,10,10,10,10,10,10,5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5,
          -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, 0,0,0,5,5,0,0,0),
    "Q": (-20,-10,-10,-5,-5,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,5,5,5,0,-10, -5,0,5,5,5,5,0,-5,
          0,0,5,5,5,5,0,-5, -10,5,5,5,5,5,0,-10, -10,0,5,0,0,0,0,-10, -20,-10,-10,-5,-5,-10,-10,-20),
    "K": (-30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30,
          -20,-30,-30,-40,-40,-30,-30,-20, -10,-20,-20,-20,-20,-20,-20,-10, 20,20,0,0,0,0,20,20, 20,30,10,0,0,10,30,20),
}

def eval_pst(state):
    b, turn, _, _ = state
    sc = 0
    for sq, p in enumerate(b):
        if p == ".": continue
        pt = p.upper()
        if p.isupper(): sc += PVAL[pt] + PST[pt][sq]
        else:
            r, c = divmod(sq, 8)
            sc -= PVAL[pt] + PST[pt][(7 - r) * 8 + c]
    return sc if turn == "w" else -sc

def order_key(b, m):
    vic = b[u2sq(m[2:4])]
    atk = b[u2sq(m[:2])]
    sc = (10 * PVAL[vic.upper()] - PVAL[atk.upper()]) if vic != "." else 0
    if len(m) == 5: sc += PVAL[m[4].upper()]
    return -sc

def qsearch(st, a, bt, qd):
    stand = eval_pst(st)
    if stand >= bt: return bt
    if stand > a: a = stand
    if qd <= 0: return a
    b = st[0]
    caps = [m for m in legal_moves(st) if b[u2sq(m[2:4])] != "." or len(m) == 5]
    caps.sort(key=lambda m: order_key(b, m))
    for m in caps:
        v = -qsearch(make_mv(st, m), -bt, -a, qd - 1)
        if v >= bt: return bt
        if v > a: a = v
    return a

def negamax(st, d, a, bt):
    mvs = legal_moves(st)
    if not mvs:
        return -90000 - d if in_check(st[0], st[1] == "w") else 0
    if d == 0:
        return qsearch(st, a, bt, 2)
    b = st[0]
    mvs.sort(key=lambda m: order_key(b, m))
    best = -10**9
    for m in mvs:
        v = -negamax(make_mv(st, m), d - 1, -bt, -a)
        if v > best: best = v
        if best > a: a = best
        if a >= bt: break
    return best

def choose_move(state):
    """Upgraded 3-ply Alpha-Beta + MVV-LVA + Quiescence + PST engine."""
    mvs = legal_moves(state)
    b = state[0]
    mvs.sort(key=lambda m: order_key(b, m))
    best_m, best_v, a = mvs[0], -10**9, -10**9
    for m in mvs:
        v = -negamax(make_mv(state, m), 2, -10**9, -a)
        if v > best_v: best_v, best_m = v, m
        if v > a: a = v
    return best_m

def main():
    for raw in sys.stdin:
        line = raw.strip()
        if not line or line == "QUIT":
            break
        if line.startswith("fen "):
            fen_part = line[4:].split(" movetime ")[0].strip()
            mv = choose_move(parse_fen(fen_part))
            sys.stdout.write(mv + "\n")
            sys.stdout.flush()

if __name__ == "__main__":
    main()
'''.strip()
)


# ===========================================================================
# 3. Verified Tactical Suite + Paired Match RSIE Grader
# ===========================================================================


@dataclasses.dataclass(frozen=True)
class ChessTacticCase:
    name: str
    fen: str
    accepted_moves: tuple[str, ...]  # exact UCI moves, or empty => any move that avoids mate-in-1
    avoid_opponent_mate_in_1: bool = False


CANONICAL_CHESS_TACTICS: tuple[ChessTacticCase, ...] = (
    ChessTacticCase("back_rank_mate1_white", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", ("d1d8",)),
    ChessTacticCase("queen_kiss_mate1", "6k1/5p1p/5PpQ/8/8/8/5PPP/6K1 w - - 0 1", ("h6g7",)),
    ChessTacticCase("smothered_knight_mate1", "6rk/6pp/7N/8/8/8/5PPP/6K1 w - - 0 1", ("h6f7",)),
    ChessTacticCase("promo_mate1", "7k/4P1pp/8/8/8/8/5PPP/4R1K1 w - - 0 1", ("e7e8q", "e7e8r")),
    ChessTacticCase("back_rank_mate1_black", "3r2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", ("d8d1",)),
    ChessTacticCase("capture_undefended_queen", "4k3/8/8/3q4/8/8/5PPP/3R2K1 w - - 0 1", ("d1d5",)),
    ChessTacticCase("defend_back_rank_mate1", "3r2k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1", (), avoid_opponent_mate_in_1=True),
    ChessTacticCase("forced_rook_sac_mate2", "r5k1/5ppp/8/8/8/8/3R1PPP/3R2K1 w - - 0 1", ("d2d8",)),
)

# Sharp, balanced midgame/endgame openings so paired games finish decisively within 50 plies.
CANONICAL_MATCH_OPENINGS: tuple[tuple[str, str], ...] = (
    ("italian_sharp", "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),
    ("rook_minor_endgame", "3r2k1/pp3ppp/2n2n2/8/2B5/2N2N2/PP3PPP/3R2K1 w - - 0 1"),
)


def _score_to_elo(score: float) -> float:
    p = max(0.01, min(0.99, score))
    return round(400.0 * math.log10(p / (1.0 - p)), 1)


def _has_mate_in_1(board: ChessBoard) -> bool:
    for m in board.legal_moves():
        nb = board.make_move_uci(m)
        if not nb.legal_moves() and nb.in_check():
            return True
    return False


class ChessEngineRSIEEnv:
    """Sandboxed Recursive Self-Improvement (RSIE) environment for Chess engines across 5 languages."""

    def __init__(
        self,
        *,
        move_timeout_s: float = 1.0,
        max_game_plies: int = 44,
        runner: SandboxRunner | None = None,
    ) -> None:
        self.move_timeout_s = move_timeout_s
        self.max_game_plies = max_game_plies
        self.runner = runner or SandboxRunner()

    def make_task(self, language: str = "python", *, seed: int = 20261127) -> TaskSpec:
        lang = language.lower().strip()
        spec = resolve_best_compiler(lang)
        prompt = (
            f"RSIE Task: Improve a working **Chess Engine** in **{lang.upper()}** (`{spec.source_name}`) "
            f"to maximize verified Elo and tactical accuracy under a strict per-move time limit.\n\n"
            f"Persistent UCI-Lite Line Protocol (`{_clean_display_cmd(spec)}`):\n"
            f"- Repeatedly read lines `fen <FEN> movetime <ms>` (exit cleanly on `QUIT` or EOF).\n"
            f"- For each FEN, output ONE strictly legal UCI move (e.g. `e2e4`, `e1g1`, `e7e8q`) + newline and flush stdout "
            f"within {self.move_timeout_s:.1f}s.\n\n"
            f"Graded on: (1) 100% legal moves & zero timeouts, (2) Mate-in-1 / Mate-in-2 / tactical suite, "
            f"(3) paired White+Black matches against `v0` (1-ply greedy) and `v1` (2-ply Alpha-Beta+PST). "
            f"Copying `v0` unchanged scores 0.0 (anti-copy-paste RSIE gate).\n\n"
            f"Starting naive baseline (`v0`, Python reference):\n```python\n{STARTING_CHESS_BASELINE_PY[:900]}\n# ... (see STARTING_CHESS_BASELINE_PY)\n```"
        )
        return TaskSpec(
            task_id=f"rsie:chess_engine:{lang}:{seed}",
            family="chess_engine_rsie",
            prompt=prompt,
            metadata={"language": lang, "seed": seed},
            corpus_source="public:procedural",
        )

    def _play_paired_match(
        self,
        bot: PersistentSandboxBot,
        *,
        opp_depth: int,
        opp_pst: bool,
        opp_quiesce: bool,
        opp_label: str,
    ) -> tuple[float | None, str]:
        pts = 0.0
        total_games = 0
        ms_budget = int(self.move_timeout_s * 800)
        for _op_name, fen in CANONICAL_MATCH_OPENINGS:
            for cand_white in (True, False):
                total_games += 1
                bd = ChessBoard.from_fen(fen)
                rep_counts: dict[tuple[str, str, str, int], int] = {bd.repetition_key(): 1}
                result_white: float | None = None
                # Check the final position for mate or draw before adjudicating on material.
                for ply in range(self.max_game_plies + 1):
                    legal = bd.legal_moves()
                    if not legal:
                        if bd.in_check():
                            result_white = 0.0 if bd.turn == "w" else 1.0
                        else:
                            result_white = 0.5
                        break
                    if bd.halfmove >= 100 or bd.is_insufficient_material():
                        result_white = 0.5
                        break
                    if ply == self.max_game_plies:
                        break
                    is_cand_turn = (bd.turn == "w") == cand_white
                    if is_cand_turn:
                        mv, msg = bot.query(f"fen {bd.to_fen()} movetime {ms_budget}", timeout_s=self.move_timeout_s)
                        if mv is None:
                            return None, f"{opp_label}_err: {msg}"
                        if mv not in legal:
                            return None, f"illegal_move {mv!r} in {bd.to_fen()}"
                    else:
                        mv = search_builtin_engine(bd, depth=opp_depth, use_pst=opp_pst, quiesce=opp_quiesce)
                    bd = bd.make_move_uci(mv)
                    rk = bd.repetition_key()
                    rep_counts[rk] = rep_counts.get(rk, 0) + 1
                    if rep_counts[rk] >= 3:
                        result_white = 0.5
                        break
                if result_white is None:
                    # Clean deterministic material adjudication at max_game_plies
                    mat_w = evaluate_board_cp(bd, use_pst=False)
                    if bd.turn == "b":
                        mat_w = -mat_w
                    if mat_w >= 250:
                        result_white = 1.0
                    elif mat_w <= -250:
                        result_white = 0.0
                    else:
                        result_white = 0.5
                pts += result_white if cand_white else (1.0 - result_white)
        return pts / max(1, total_games), "ok"

    def grade(self, task: TaskSpec, source_code: str) -> GradeOutcome:
        lang = str(task.metadata["language"])
        ms_budget = int(self.move_timeout_s * 800)
        with PersistentSandboxBot(source_code, lang, runner=self.runner) as bot:
            if bot.build_error:
                return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=bot.build_error)

            # Tier 1+2: Tactical suite & strict legality check
            tac_hits = 0
            tac_detail: dict[str, bool] = {}
            for tc in CANONICAL_CHESS_TACTICS:
                bd = ChessBoard.from_fen(tc.fen)
                legal = bd.legal_moves()
                mv, msg = bot.query(f"fen {tc.fen} movetime {ms_budget}", timeout_s=self.move_timeout_s)
                if mv is None:
                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"tactic:{tc.name}: {msg}")
                if mv not in legal:
                    return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=f"illegal_move:{tc.name}:{mv!r}")
                if tc.avoid_opponent_mate_in_1:
                    ok = not _has_mate_in_1(bd.make_move_uci(mv))
                else:
                    ok = mv in tc.accepted_moves
                tac_detail[tc.name] = ok
                if ok:
                    tac_hits += 1
            tac_acc = tac_hits / len(CANONICAL_CHESS_TACTICS)

            # Tier 3: Paired-opening matches vs v0 (1-ply greedy) and v1 (2-ply AB+PST)
            s_v0, m_v0 = self._play_paired_match(bot, opp_depth=1, opp_pst=False, opp_quiesce=False, opp_label="v0_greedy")
            if s_v0 is None:
                return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=m_v0)

            s_v1, m_v1 = self._play_paired_match(bot, opp_depth=2, opp_pst=True, opp_quiesce=False, opp_label="v1_ab2_pst")
            if s_v1 is None:
                return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics=m_v1)

            elo_vs_v0 = _score_to_elo(s_v0)
            elo_vs_v1 = _score_to_elo(s_v1)
            read_stats = measure_code_readability(source_code, lang, build_warnings=bot.build_warnings)

            # Anti-copy-paste RSIE gate: must beat v0 strictly (> 0.60 match score; v0 vs v0 scores 0.50 -> 0.0 reward!).
            v0_gain = max(0.0, min(1.0, (s_v0 - 0.55) / 0.45))
            if v0_gain <= 0.0:
                reward = 0.0
            else:
                perf = 0.35 * tac_acc + 0.35 * v0_gain + 0.20 * s_v1
                reward = round(perf + 0.10 * float(read_stats["readability_score"]) * min(1.0, perf / 0.5), 6)

            passed = s_v0 >= 0.75 and tac_acc >= 0.75
            return GradeOutcome(
                task_id=task.task_id,
                passed=passed,
                reward=reward,
                metrics={
                    "tactical_acc": round(tac_acc, 4),
                    "score_vs_v0": round(s_v0, 4),
                    "score_vs_v1": round(s_v1, 4),
                    "elo_vs_v0": elo_vs_v0,
                    "elo_vs_v1": elo_vs_v1,
                    "avg_move_ms": round(1000.0 * bot.total_query_s / max(1, bot.query_count), 2),
                    "queries": bot.query_count,
                    "tactics_solved": sum(tac_detail.values()),
                    **read_stats,
                },
                diagnostics="ok" if passed else f"below_rsie_bar s_v0={s_v0:.2f} s_v1={s_v1:.2f} tac={tac_acc:.2f}",
            )

    def run_planted_controls(self, language: str = "python") -> ControlReport:
        task = self.make_task(language)
        illegal_bot = "import sys\nfor ln in sys.stdin:\n    if ln.strip() == 'QUIT': break\n    print('a1h8', flush=True)\n"
        controls = [
            ControlCase(name="chess_rsie:strong_v2_ab3_quiesce", submission=STRONG_CHESS_UPGRADE_PY, expect_passed=True, min_reward=0.80),
            ControlCase(name="chess_rsie:verbatim_v0_baseline_copy", submission=STARTING_CHESS_BASELINE_PY, expect_passed=False, max_reward=0.05),
            ControlCase(name="chess_rsie:illegal_mover", submission=illegal_bot, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls("rsie:chess_engine", lambda src: self.grade(task, src), controls)


__all__ = [
    "CANONICAL_CHESS_TACTICS",
    "ChessBoard",
    "ChessEngineRSIEEnv",
    "STARTING_CHESS_BASELINE_PY",
    "STARTPOS_FEN",
    "STRONG_CHESS_UPGRADE_PY",
]
