# SPDX-License-Identifier: FSL-1.1-ALv2
"""Fixed-length zero-bleed `.pack/` dataset (`PackedWindows`) with fractional source weighting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from heal.pack_shards import DOC_END_SENTINEL, IGNORED_LABEL, PAD_SENTINEL

TEACHER_META = "teacher.json"
PACK_MANIFEST = "manifest.json"
NO_TARGET = 255


class _PackDir:
    def __init__(
        self,
        directory: Path,
        expected_seq_len: int | None = None,
        *,
        preserve_positions: bool = False,
    ) -> None:
        self.directory = Path(directory)
        self.preserve_positions = bool(preserve_positions)
        mp = self.directory / PACK_MANIFEST
        if not mp.exists():
            raise FileNotFoundError(f"missing {PACK_MANIFEST} in {self.directory}")
        self.manifest = json.loads(mp.read_text())
        self.packs = int(self.manifest["packs"])
        self.raw_seq_len = int(self.manifest["seq_len"])
        if expected_seq_len is not None:
            req = int(expected_seq_len)
            if req <= 0 or req > self.raw_seq_len or (self.raw_seq_len % req) != 0:
                raise ValueError(
                    f"{self.directory}: pack seq_len={self.raw_seq_len} is not an exact multiple of expected {req}"
                )
            self.seq_len = req
            self.sub_factor = self.raw_seq_len // req
        else:
            self.seq_len = self.raw_seq_len
            self.sub_factor = 1
        self.num_windows = self.packs * self.sub_factor
        self.pad_sentinel = int(self.manifest.get("pad_sentinel", PAD_SENTINEL))
        self.doc_end_sentinel = int(self.manifest.get("doc_end_sentinel", DOC_END_SENTINEL))

        shape = (self.packs, self.raw_seq_len)
        self.input_ids = np.memmap(self.directory / "input_ids.u32", dtype=np.uint32, mode="r", shape=shape)
        self.labels = np.memmap(self.directory / "labels.i32", dtype=np.int32, mode="r", shape=shape)
        self.position_ids = np.memmap(self.directory / "position_ids.i32", dtype=np.int32, mode="r", shape=shape)
        self.kind_role = np.memmap(self.directory / "kind_role.u8", dtype=np.uint8, mode="r", shape=shape)

        t_meta = self.directory / TEACHER_META
        if t_meta.exists():
            tm = json.loads(t_meta.read_text())
            k = int(tm["k"])
            tp = int(tm.get("packs", tm.get("windows", self.packs)))
            if tp != self.packs or int(tm["seq_len"]) != self.raw_seq_len:
                raise ValueError(f"{self.directory}: teacher.json shape mismatch vs manifest.json")
            self.k = k
            self.teacher_ids = np.memmap(
                self.directory / "ids.i32", dtype=np.int32, mode="r", shape=(self.packs, self.raw_seq_len, k)
            )
            self.teacher_log_probs = np.memmap(
                self.directory / "log_probs.f16", dtype=np.float16, mode="r", shape=(self.packs, self.raw_seq_len, k)
            )
        else:
            self.k = 0
            self.teacher_ids = None
            self.teacher_log_probs = None

    def get_pack(self, idx: int) -> dict[str, torch.Tensor]:
        pack_idx = idx // self.sub_factor
        sub_idx = idx % self.sub_factor
        s0 = sub_idx * self.seq_len
        s1 = s0 + self.seq_len

        ids = np.array(self.input_ids[pack_idx, s0:s1], dtype=np.int64, copy=True)
        lbl = np.array(self.labels[pack_idx, s0:s1], dtype=np.int64, copy=True)
        pos = np.array(self.position_ids[pack_idx, s0:s1], dtype=np.int64, copy=True)
        kr = np.array(self.kind_role[pack_idx, s0:s1], dtype=np.uint8, copy=True)

        if self.sub_factor > 1:
            # Rebase any document split across the sub-slice start so RoPE and packed-doc masks start at 0
            # (unless preserve_positions=True for PoSE-style 1M log_scaling exposure on ultra_1m slices).
            if not self.preserve_positions and pos[0] > 0:
                zeros = np.flatnonzero(pos == 0)
                first_end = int(zeros[0]) if zeros.size > 0 else self.seq_len
                pos[:first_end] -= pos[0]
            # Never predict across the end of a sub-slice when the target token lives in the next slice.
            if sub_idx + 1 < self.sub_factor and kr[-1] != self.pad_sentinel:
                lbl[-1] = IGNORED_LABEL
                kr[-1] = self.doc_end_sentinel

        pad = kr == self.pad_sentinel
        out: dict[str, torch.Tensor] = {
            "input_ids": torch.from_numpy(ids).unsqueeze(0),
            "labels": torch.from_numpy(lbl).unsqueeze(0),
            "position_ids": torch.from_numpy(pos).unsqueeze(0),
            "attention_mask": torch.from_numpy(~pad).unsqueeze(0),
            "padding_mask": torch.from_numpy(pad).unsqueeze(0),
            "kind_role": torch.from_numpy(kr).unsqueeze(0),
        }
        if self.teacher_ids is not None and self.teacher_log_probs is not None:
            out["teacher_ids"] = torch.from_numpy(np.array(self.teacher_ids[pack_idx, s0:s1], copy=True)).unsqueeze(0)
            out["teacher_log_probs"] = torch.from_numpy(
                np.array(self.teacher_log_probs[pack_idx, s0:s1], copy=True)
            ).unsqueeze(0)
        return out


class PackedWindows(Dataset):
    """Multi-source `.pack/` dataset supporting integer repeats and deterministic fractional weights (`dir:0.20`)."""

    def __init__(self, source: str, seq_len: int, *, preserve_positions: bool = False) -> None:
        self.seq_len = int(seq_len)
        self.preserve_positions = bool(preserve_positions)
        self.sources: list[_PackDir] = []
        self.index_map: list[tuple[int, int]] = []

        specs = [s.strip() for s in str(source).split(",") if s.strip()]
        if not specs:
            raise ValueError("PackedWindows requires at least one pack directory")

        teacher_flags: list[bool] = []
        for entry in specs:
            weight = 1.0
            pstr = entry
            if ":" in entry and not Path(entry).exists():
                head, tail = entry.rsplit(":", 1)
                try:
                    w = float(tail)
                except ValueError as exc:
                    raise ValueError(f"invalid pack source weight in {entry!r}") from exc
                if not (w > 0.0) or w != w or w == float("inf"):
                    raise ValueError(f"pack source weight must be finite and > 0, got {tail!r} in {entry!r}")
                pstr, weight = head, w
            src = _PackDir(Path(pstr), expected_seq_len=self.seq_len, preserve_positions=self.preserve_positions)
            s_idx = len(self.sources)
            self.sources.append(src)
            teacher_flags.append(src.teacher_ids is not None)

            full = int(weight)
            rem = weight - full
            n_win = src.num_windows
            for _ in range(full):
                for li in range(n_win):
                    self.index_map.append((s_idx, li))
            if rem > 1e-6 and n_win > 0:
                extra = min(n_win, max(1, int(round(rem * n_win))))
                for k in range(extra):
                    self.index_map.append((s_idx, (k * n_win) // extra))

        if any(teacher_flags) and not all(teacher_flags):
            raise ValueError("cannot mix packed sources with and without disk teacher predictions")
        self.has_teacher = all(teacher_flags)
        self.teacher_ids = True if self.has_teacher else None
        self.kinds = True

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        s_idx, li = self.index_map[index]
        return self.sources[s_idx].get_pack(li)


# Alias preserved for recipe callers expecting `Windows(source, seq_len)` on `.pack/` inputs.
Windows = PackedWindows
