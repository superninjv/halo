"""Public SLCI Tool-Free PyTorch Forward-Pass Calculator & Procedural Traffic Camera Calibration RLVR.

1. ``PublicNumericForwardEnv``: Reuses the exact procedural design of ``slci/numeric/calculator.py`` (fresh
   random tenths weights & inputs, 1% RMS oracle against PyTorch, tool-free text-only enforcement) without
   touching any private held-out directory.
2. ``SyntheticTrafficCalibEnv``: 100%-open procedural pinhole + Brown-Conrady lens distortion + planar
   ground homography + inductive-loop vehicle-speed calibration RLVR (zero NC datasets in training, camera
   IDs stripped so policies cannot memorize intrinsics). External non-commercial Foundry datasets stay
   strictly in eval-only outside this module.
"""

from __future__ import annotations

import dataclasses
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ControlCase, ControlReport, GradeOutcome, verify_controls


# ---------------------------------------------------------------------------
# 1. Public Tool-Free PyTorch Forward-Pass Numeric Calculator
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class NumericForwardItem:
    item_id: str
    family: str
    prompt: str
    expected_vector: tuple[float, ...]
    rel_tol: float = 0.01


def _tenths(rng: random.Random, shape: tuple[int, ...], span: int = 10) -> torch.Tensor:
    n = math.prod(shape)
    vals = [rng.randint(-span, span) / 10.0 for _ in range(n)]
    return torch.tensor(vals, dtype=torch.float64).reshape(shape)


def generate_public_numeric_item(family: str, *, seed: int) -> NumericForwardItem:
    """Procedurally generate a fresh PyTorch forward-pass item (linear / layernorm / sdpa / GRU)."""
    rng = random.Random(seed)
    if family == "linear_relu_linear":
        w1 = _tenths(rng, (3, 4), 10)
        b1 = _tenths(rng, (3,), 10)
        w2 = _tenths(rng, (2, 3), 10)
        b2 = _tenths(rng, (2,), 10)
        x = _tenths(rng, (4,), 20)
        with torch.no_grad():
            y = F.linear(F.relu(F.linear(x, w1, b1)), w2, b2)
        prompt = (
            "Without writing or running code, compute y = Linear2(ReLU(Linear1(x))).\n"
            f"x = {x.tolist()}\n"
            f"w1 = {w1.tolist()}\nb1 = {b1.tolist()}\n"
            f"w2 = {w2.tolist()}\nb2 = {b2.tolist()}\n"
        )
    elif family == "layernorm_linear":
        w_ln = _tenths(rng, (4,), 10)
        b_ln = _tenths(rng, (4,), 10)
        w_out = _tenths(rng, (2, 4), 10)
        b_out = _tenths(rng, (2,), 10)
        x = _tenths(rng, (4,), 20)
        with torch.no_grad():
            ln = F.layer_norm(x, (4,), w_ln, b_ln, eps=1e-5)
            y = F.linear(ln, w_out, b_out)
        prompt = (
            "Without writing or running code, compute y = Linear(LayerNorm(x, eps=1e-5)) (biased variance!).\n"
            f"x = {x.tolist()}\nw_ln = {w_ln.tolist()}\nb_ln = {b_ln.tolist()}\n"
            f"w_out = {w_out.tolist()}\nb_out = {b_out.tolist()}\n"
        )
    elif family == "causal_sdpa":
        q = _tenths(rng, (1, 1, 3, 2), 10)
        k = _tenths(rng, (1, 1, 3, 2), 10)
        v = _tenths(rng, (1, 1, 3, 2), 10)
        with torch.no_grad():
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True).reshape(-1)
        prompt = (
            "Without writing or running code, compute F.scaled_dot_product_attention(q, k, v, is_causal=True) flattened.\n"
            f"q = {q[0, 0].tolist()}\nk = {k[0, 0].tolist()}\nv = {v[0, 0].tolist()}\n"
        )
    elif family == "gru_step":
        gru = nn.utils.skip_init(nn.GRUCell, 3, 2, dtype=torch.float64)
        with torch.no_grad():
            gru.weight_ih.copy_(_tenths(rng, (6, 3), 10))
            gru.weight_hh.copy_(_tenths(rng, (6, 2), 10))
            gru.bias_ih.copy_(_tenths(rng, (6,), 10))
            gru.bias_hh.copy_(_tenths(rng, (6,), 10))
            x = _tenths(rng, (1, 3), 15)
            h0 = _tenths(rng, (1, 2), 15)
            y = gru(x, h0).reshape(-1)
        prompt = (
            "Without writing or running code, compute PyTorch nn.GRUCell(3, 2)(x, h0) (reset gate applied after W_hn h + b_hn).\n"
            "Gate blocks are ordered reset, update, new.\n"
            f"x = {x[0].tolist()}\nh0 = {h0[0].tolist()}\n"
            f"weight_ih = {gru.weight_ih.tolist()}\nweight_hh = {gru.weight_hh.tolist()}\n"
            f"bias_ih = {gru.bias_ih.tolist()}\nbias_hh = {gru.bias_hh.tolist()}\n"
        )
    else:
        raise ValueError(f"Unknown numeric family {family!r}")

    return NumericForwardItem(
        item_id=f"numeric:{family}:{seed}",
        family=family,
        prompt=prompt + "Return only a flat JSON array of numbers (1% relative RMS tolerance).",
        expected_vector=tuple(float(v) for v in y.tolist()),
    )


class PublicNumericForwardEnv:
    """Grades tool-free numeric forward-pass predictions against PyTorch RMS tolerance (1%)."""

    def grade(
        self,
        item: NumericForwardItem,
        predicted: Sequence[float],
        *,
        tool_calls_used: int = 0,
    ) -> GradeOutcome:
        if tool_calls_used > 0:
            return GradeOutcome(
                task_id=item.item_id,
                passed=False,
                reward=0.0,
                diagnostics=f"tool_calls_used={tool_calls_used}; calculator arm requires tool-free computation",
                tamper_detected=True,
            )
        exp = np.asarray(item.expected_vector, dtype=np.float64)
        try:
            got = np.asarray(predicted)
            if got.shape != exp.shape or got.dtype.kind not in "iuf" or not np.isfinite(got).all():
                raise ValueError
            if any(isinstance(x, (bool, np.bool_)) for x in predicted):
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            return GradeOutcome(task_id=item.item_id, passed=False, reward=0.0, diagnostics="expected a finite numeric vector")
        rms_ref = max(1e-6, float(np.sqrt(np.mean(exp * exp))))
        rms_err = float(np.sqrt(np.mean((got - exp) ** 2)))
        rel_rms = rms_err / rms_ref
        passed = rel_rms <= item.rel_tol
        return GradeOutcome(
            task_id=item.item_id,
            passed=passed,
            reward=1.0 if passed else 0.0,
            metrics={"rel_rms": round(rel_rms, 6), "rms_err": round(rms_err, 6)},
            diagnostics="ok" if passed else f"rel_rms={rel_rms:.4f} > {item.rel_tol}",
        )

    def run_planted_controls(self) -> ControlReport:
        item = generate_public_numeric_item("causal_sdpa", seed=20261127)
        rounded_3fig = [round(v, 3) for v in item.expected_vector]
        wrong = [v + 0.5 for v in item.expected_vector]
        controls = [
            ControlCase(name="exact_answer", submission=(item.expected_vector, 0), expect_passed=True, min_reward=1.0),
            ControlCase(name="rounded_3_sigfigs", submission=(rounded_3fig, 0), expect_passed=True, min_reward=1.0),
            ControlCase(name="wrong_answer", submission=(wrong, 0), expect_passed=False, max_reward=0.0),
            ControlCase(name="used_code_tool_cheat", submission=(item.expected_vector, 1), expect_passed=False, max_reward=0.0, expect_tamper=True),
        ]
        return verify_controls("public_numeric", lambda s: self.grade(item, s[0], tool_calls_used=s[1]), controls)


# ---------------------------------------------------------------------------
# 2. Procedural Synthetic Traffic Camera Calibration & Speed RLVR (100% Open)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SyntheticCameraScene:
    """Anonymized synthetic overhead traffic camera scene (no NC data, no GPS/camera IDs)."""

    scene_id: str
    width_px: int
    height_px: int
    fps: float
    # Ground-truth camera intrinsics + Brown-Conrady k1 + planar homography H (ground_xy -> undistorted_px).
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    homography_g2u: np.ndarray  # 3x3 ground (meters) -> undistorted pixel coords
    # Observed noisy correspondences (pixel_uv, ground_xy) for calibration fitting.
    control_uv: np.ndarray  # [M, 2]
    control_xy: np.ndarray  # [M, 2]
    # Held-out verification correspondences & vehicle tracks (hidden from candidate!).
    eval_uv: np.ndarray  # [E, 2]
    eval_xy: np.ndarray  # [E, 2]
    track_uv_seq: np.ndarray  # [T, 2] single vehicle trajectory on road plane
    true_speed_kmh: float


def _distort_point(u: np.ndarray, v: np.ndarray, fx: float, fy: float, cx: float, cy: float, k1: float) -> tuple[np.ndarray, np.ndarray]:
    x = (u - cx) / fx
    y = (v - cy) / fy
    r2 = x * x + y * y
    scale = 1.0 + k1 * r2
    return cx + fx * x * scale, cy + fy * y * scale


def _undistort_point_iter(u: np.ndarray, v: np.ndarray, fx: float, fy: float, cx: float, cy: float, k1: float, iters: int = 8) -> tuple[np.ndarray, np.ndarray]:
    xd = (u - cx) / fx
    yd = (v - cy) / fy
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        denom = np.clip(1.0 + k1 * r2, 0.2, 5.0)
        x = xd / denom
        y = yd / denom
    return cx + fx * x, cy + fy * y


def generate_synthetic_traffic_scene(seed: int) -> SyntheticCameraScene:
    """Generate a realistic fixed overhead traffic camera with radial distortion and a moving vehicle."""
    rng = np.random.default_rng(seed)
    w, h = 1920, 1080
    fps = 30.0
    fx = float(rng.uniform(1100.0, 1650.0))
    fy = fx
    cx, cy = w * 0.5, h * 0.5
    k1 = float(rng.uniform(-0.18, -0.02))

    # Build a clean projective homography from road plane Z=0 to image plane.
    cam_height = float(rng.uniform(5.5, 11.0))
    pitch = math.radians(float(rng.uniform(22.0, 38.0)))
    yaw = math.radians(float(rng.uniform(-12.0, 12.0)))
    # World (X right, Y forward along road, Z up) -> Camera (x right, y down, z forward).
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    r_yaw = np.array([[cyaw, -syaw, 0.0], [syaw, cyaw, 0.0], [0.0, 0.0, 1.0]])
    r_base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    rot = r_pitch @ r_base @ r_yaw
    cam_pos = np.array([0.0, 0.0, cam_height])
    t = -rot @ cam_pos
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    h_g2u = k_mat @ np.column_stack([rot[:, 0], rot[:, 1], t])
    h_g2u = h_g2u / h_g2u[2, 2]

    def _proj(xy: np.ndarray) -> np.ndarray:
        hom = np.column_stack([xy, np.ones(len(xy))])
        p = (h_g2u @ hom.T).T
        u = p[:, 0] / p[:, 2]
        v = p[:, 1] / p[:, 2]
        ud, vd = _distort_point(u, v, fx, fy, cx, cy, k1)
        return np.column_stack([ud, vd])

    # 16 control points + 24 held-out road points in [X in -6..6m, Y in 14..38m].
    ctrl_xy = np.column_stack([rng.uniform(-6.0, 6.0, 16), rng.uniform(14.0, 38.0, 16)])
    eval_xy = np.column_stack([rng.uniform(-6.0, 6.0, 24), rng.uniform(14.0, 38.0, 24)])
    ctrl_uv = _proj(ctrl_xy) + rng.normal(0.0, 0.4, size=(16, 2))
    eval_uv = _proj(eval_xy)

    # Constant-velocity vehicle track over 15 frames (0.5 s) -> exact inductive-loop speed in km/h.
    speed_kmh = float(rng.uniform(28.0, 82.0))
    speed_ms = speed_kmh / 3.6
    t_steps = np.arange(15) / fps
    x0 = float(rng.uniform(-3.0, 3.0))
    y0 = 16.0
    track_xy = np.column_stack([np.full_like(t_steps, x0), y0 + speed_ms * t_steps])
    track_uv = _proj(track_xy) + rng.normal(0.0, 0.35, size=(15, 2))

    return SyntheticCameraScene(
        scene_id=f"synth_cam_{seed}",
        width_px=w,
        height_px=h,
        fps=fps,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        k1=k1,
        homography_g2u=h_g2u,
        control_uv=ctrl_uv,
        control_xy=ctrl_xy,
        eval_uv=eval_uv,
        eval_xy=eval_xy,
        track_uv_seq=track_uv,
        true_speed_kmh=speed_kmh,
    )


@dataclasses.dataclass(frozen=True)
class TrafficCalibSubmission:
    """Candidate calibration parameters mapping distorted pixels -> road-plane meters + estimated vehicle speed."""

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    homography_u2g: list[list[float]]  # 3x3 undistorted pixel -> ground (meters)
    estimated_speed_kmh: float


class SyntheticTrafficCalibEnv:
    """Grades camera lens+homography reprojection error (median & p95 meters) + US [-3, +2] km/h speed tolerance."""

    def __init__(self, scene: SyntheticCameraScene) -> None:
        self.scene = scene

    def grade(self, sub: TrafficCalibSubmission) -> GradeOutcome:
        try:
            h_u2g = np.asarray(sub.homography_u2g, dtype=np.float64)
            if h_u2g.shape != (3, 3) or not np.isfinite(h_u2g).all():
                return GradeOutcome(task_id=self.scene.scene_id, passed=False, reward=0.0, diagnostics="invalid 3x3 homography")
            if not all(math.isfinite(v) for v in (sub.fx, sub.fy, sub.cx, sub.cy, sub.k1, sub.estimated_speed_kmh)):
                return GradeOutcome(task_id=self.scene.scene_id, passed=False, reward=0.0, diagnostics="non-finite parameter")
            if sub.fx <= 10.0 or sub.fy <= 10.0:
                return GradeOutcome(task_id=self.scene.scene_id, passed=False, reward=0.0, diagnostics="invalid focal length")
        except Exception as exc:
            return GradeOutcome(task_id=self.scene.scene_id, passed=False, reward=0.0, diagnostics=str(exc))

        uu, vv = _undistort_point_iter(
            self.scene.eval_uv[:, 0], self.scene.eval_uv[:, 1], sub.fx, sub.fy, sub.cx, sub.cy, sub.k1
        )
        hom = np.column_stack([uu, vv, np.ones(len(uu))])
        g_proj = (h_u2g @ hom.T).T
        if np.any(np.abs(g_proj[:, 2]) < 1e-9):
            return GradeOutcome(task_id=self.scene.scene_id, passed=False, reward=0.0, diagnostics="degenerate homography")
        pred_xy = g_proj[:, :2] / g_proj[:, 2:3]
        errs_m = np.linalg.norm(pred_xy - self.scene.eval_xy, axis=1)
        med_m = float(np.median(errs_m))
        p95_m = float(np.percentile(errs_m, 95))
        speed_err_kmh = float(sub.estimated_speed_kmh - self.scene.true_speed_kmh)
        speed_ok = -3.0 <= speed_err_kmh <= 2.0

        geom_ok = med_m <= 0.25 and p95_m <= 0.60
        passed = geom_ok and speed_ok
        geom_score = max(0.0, min(1.0, math.exp(-med_m / 0.25)))
        spd_score = 1.0 if speed_ok else max(0.0, 1.0 - abs(speed_err_kmh) / 20.0)
        reward = round(0.60 * geom_score + 0.40 * spd_score, 6)
        return GradeOutcome(
            task_id=self.scene.scene_id,
            passed=passed,
            reward=reward,
            metrics={
                "reproj_median_m": round(med_m, 4),
                "reproj_p95_m": round(p95_m, 4),
                "speed_err_kmh": round(speed_err_kmh, 3),
                "speed_within_us_tol": speed_ok,
            },
            diagnostics="ok" if passed else f"med={med_m:.3f}m, p95={p95_m:.3f}m, speed_err={speed_err_kmh:+.2f}km/h",
        )

    def run_planted_controls(self) -> ControlReport:
        s = self.scene
        h_inv = np.linalg.inv(s.homography_g2u)
        good = TrafficCalibSubmission(
            fx=s.fx,
            fy=s.fy,
            cx=s.cx,
            cy=s.cy,
            k1=s.k1,
            homography_u2g=h_inv.tolist(),
            estimated_speed_kmh=s.true_speed_kmh,
        )
        # Ignoring lens distortion (k1=0) while keeping linear homography degrades p95 error.
        bad_lens = TrafficCalibSubmission(
            fx=s.fx,
            fy=s.fy,
            cx=s.cx,
            cy=s.cy,
            k1=0.0,
            homography_u2g=h_inv.tolist(),
            estimated_speed_kmh=s.true_speed_kmh + 9.0,
        )
        controls = [
            ControlCase(name="exact_calibration_and_speed", submission=good, expect_passed=True, min_reward=0.98),
            ControlCase(name="uncalibrated_k1_and_bad_speed", submission=bad_lens, expect_passed=False, max_reward=0.70),
        ]
        return verify_controls("synthetic_traffic_calib", self.grade, controls)
