"""Perft-verified Chess rules & RSIE Chess Engine RLVR planted-control tests."""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.chess_engine_rsie import (
    CANONICAL_CHESS_TACTICS,
    ChessBoard,
    ChessEngineRSIEEnv,
    STARTPOS_FEN,
)


def test_chess_rules_perft_startpos_and_kiwipete() -> None:
    """Verify exact FIDE move generation (castling, en passant, promotions, pins) against standard Perft values."""
    start = ChessBoard.from_fen(STARTPOS_FEN)
    assert start.perft(1) == 20
    assert start.perft(2) == 400
    assert start.perft(3) == 8902

    kiwipete = ChessBoard.from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    assert kiwipete.perft(1) == 48
    assert kiwipete.perft(2) == 2039


def test_all_canonical_tactics_are_legal_and_sound() -> None:
    for tc in CANONICAL_CHESS_TACTICS:
        bd = ChessBoard.from_fen(tc.fen)
        legal = set(bd.legal_moves())
        for mv in tc.accepted_moves:
            assert mv in legal, f"Tactic {tc.name} move {mv} not legal in {tc.fen}"
            if "mate1" in tc.name:
                nb = bd.make_move_uci(mv)
                assert not nb.legal_moves() and nb.in_check(), f"{tc.name} move {mv} is not checkmate!"


def test_chess_engine_rsie_planted_controls_in_bwrap() -> None:
    """Strong v2 (3-ply AB+PST+Quiescence) crushes v0; verbatim v0 copy-paste scores 0.0; illegal mover scores 0.0."""
    env = ChessEngineRSIEEnv(move_timeout_s=2.0, max_game_plies=36)
    rep = env.run_planted_controls("python")
    assert rep.all_passed, f"Chess RSIE controls failed: {rep.results}"
