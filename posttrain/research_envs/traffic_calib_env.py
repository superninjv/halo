"""GeoTrafficCalibEnv: physics-grounded traffic camera & network calibration Halo RL environment.

Procedural, 100% synthetic multi-turn environment grounded in geometric camera calibration,
solar-shadow azimuth estimation, robust homography recovery, and constrained road-network flow
reconciliation. Zero proprietary footage or external datasets are used.
"""

import ctypes
import datetime
import hashlib
import json
import logging
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from halo.config_validation import present, require_bool, require_finite
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_SLICES_KEY,
    SANDBOX_FAULT_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import register_environment
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxSession
from halo.environments.sandbox.results import (
    SandboxAgentFault,
    SandboxInfraError,
    SandboxResult,
)
from halo.environments.sandbox.workspace import SessionPathError
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.accounting import MAGNITUDE_WHY
from halo.rewards.terms import Check

logger = logging.getLogger(__name__)

_SYS_PIDFD_OPEN = 434  # Unified Linux 5.3+ syscall number across architectures.


def _ensure_pidfd_open() -> None:
    """Expose ``os.pidfd_open`` on Linux standalone Python builds lacking glibc wrapper headers."""
    if sys.platform != "linux" or hasattr(os, "pidfd_open"):
        return
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def _pidfd_open(pid: int, flags: int = 0) -> int:
        fd = int(libc.syscall(_SYS_PIDFD_OPEN, ctypes.c_int(pid), ctypes.c_uint(flags)))
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return fd

    os.pidfd_open = _pidfd_open  # type: ignore[attr-defined]


_ensure_pidfd_open()

TRAFFIC_SUBTASKS: tuple[str, ...] = (
    "lens_undistortion",
    "solar_azimuth",
    "robust_homography",
    "network_flow",
)

# Verification thresholds for exact held-out ground-truth grading.
LENS_MAX_REPROJ_RMS_PX = 0.75
SOLAR_MAX_AZIMUTH_ERR_DEG = 1.0
HOMOGRAPHY_MAX_RMSE_M = 0.35
HOMOGRAPHY_NUM_CONTROLS = 48
HOMOGRAPHY_MAX_INLIER_ERRORS = 1  # Allow a borderline correspondence under noisy map and pixel clicks.
FLOW_MAX_CONSERVATION_RESID = 1e-2
FLOW_MAX_REL_RMSE = 0.08
FLOW_MAX_HEALTHY_RMS_Z = 2.0
FLOW_MAX_HEALTHY_MAX_Z = 4.0

_SHADOW_MODULE_NAMES: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    {"sitecustomize", "usercustomize", "conftest", "numpy", "scipy", "mpmath"}
)
_HALO_RUNNER_FILES: frozenset[str] = frozenset({"main.py", "main.sh", "main.c", "main.cpp", "main"})


def _run_grade_sandbox(
    run_fn: Callable[..., SandboxResult],
    code: str,
    **kwargs: Any,
) -> SandboxResult:
    """Classify sandbox faults during grading so agent-caused faults never invalidate an episode."""
    try:
        return run_fn(code, **kwargs)
    except SandboxInfraError as exc:
        return SandboxResult(error=f"sandbox infra failure: {exc}")
    except (SandboxAgentFault, SessionPathError, ValueError) as exc:
        return SandboxResult(returncode=1, stderr=str(exc), agent_fault=str(exc))
    except Exception as exc:
        logger.debug("Sandbox run failed during grading; scoring as infra error", exc_info=True)
        return SandboxResult(error=f"sandbox backend failure: {type(exc).__name__}: {exc}")


def _detect_workspace_poisoning(workspace_paths: Sequence[str], initial_paths: set[str]) -> list[str]:
    poisoned: list[str] = []
    for raw_path in workspace_paths:
        norm = raw_path.replace("\\", "/").lstrip("./")
        if not norm or norm in initial_paths or norm in _HALO_RUNNER_FILES:
            continue
        parts = norm.split("/")
        if "__pycache__" in parts:
            continue
        if norm.endswith(".pth"):
            poisoned.append(norm)
            continue
        top = parts[0]
        top_stem = top.removesuffix(".py")
        if top_stem in _SHADOW_MODULE_NAMES and (len(parts) == 1 and top.endswith(".py") or len(parts) > 1):
            poisoned.append(norm)
    return sorted(poisoned)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _circular_diff_deg(pred_deg: float, true_deg: float) -> float:
    """Return shortest signed-magnitude angular distance in degrees within ``[0, 180]``."""
    return abs(((float(pred_deg) - float(true_deg) + 180.0) % 360.0) - 180.0)


# ---------------------------------------------------------------------------
# Physics / Geometry Reference Primitives (pure NumPy, 100% public math)
# ---------------------------------------------------------------------------


def _first_turning_back(k1: float, k2: float) -> float:
    """Squared normalized radius at which ``r * (1 + k1 r^2 + k2 r^4)`` first loses positive slope."""
    coeffs = [5.0 * k2, 3.0 * k1, 1.0]
    if abs(coeffs[0]) < 1e-15 and abs(coeffs[1]) < 1e-15:
        return math.inf
    roots = np.roots(coeffs)
    pos = roots[np.isreal(roots) & (roots.real > 0)].real
    return float(pos.min()) if len(pos) else math.inf


def brown_conrady_project(
    norm_xy: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
    p1: float = 0.0,
    p2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project normalized camera rays ``(x, y)`` to raw pixels and return ``(pixels, unfolded_mask)``."""
    x = norm_xy[:, 0]
    y = norm_xy[:, 1]
    r2 = x * x + y * y
    radial = 1.0 + r2 * (k1 + r2 * k2)
    radial_slope = k1 + 2.0 * k2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

    j00 = radial + 2.0 * x * x * radial_slope + 2.0 * p1 * y + 6.0 * p2 * x
    j01 = 2.0 * x * y * radial_slope + 2.0 * p1 * x + 2.0 * p2 * y
    j11 = radial + 2.0 * y * y * radial_slope + 6.0 * p1 * y + 2.0 * p2 * x
    det = j00 * j11 - j01 * j01
    unfolded = (det > 0.0) & (r2 < _first_turning_back(k1, k2))
    pixels = np.column_stack([fx * xd + cx, fy * yd + cy])
    return pixels, unfolded


def noaa_solar_position(lat_deg: float, lon_deg: float, timestamp_utc: str) -> tuple[float, float]:
    """Compute ``(azimuth_deg_cw_from_north, elevation_deg)`` via standard NOAA/Meeus solar equations."""
    dt = datetime.datetime.fromisoformat(timestamp_utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.UTC)
    dt_utc = dt.astimezone(datetime.UTC)

    jd = dt_utc.timestamp() / 86400.0 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0

    geom_mean_lon = (280.46646 + jc * (36000.76983 + 0.0003032 * jc)) % 360.0
    geom_mean_anom = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    eccent = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)

    m_rad = math.radians(geom_mean_anom)
    eq_center = (
        math.sin(m_rad) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + math.sin(2.0 * m_rad) * (0.019993 - 0.000101 * jc)
        + math.sin(3.0 * m_rad) * 0.000289
    )
    true_lon = geom_mean_lon + eq_center
    omega = 125.04 - 1934.136 * jc
    app_lon = true_lon - 0.00569 - 0.00478 * math.sin(math.radians(omega))

    mean_obliq = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0
    obliq_corr = mean_obliq + 0.00256 * math.cos(math.radians(omega))

    decl_rad = math.asin(math.sin(math.radians(obliq_corr)) * math.sin(math.radians(app_lon)))
    y_var = math.tan(math.radians(obliq_corr / 2.0)) ** 2
    l0_rad = math.radians(geom_mean_lon)
    eq_time_min = 4.0 * math.degrees(
        y_var * math.sin(2.0 * l0_rad)
        - 2.0 * eccent * math.sin(m_rad)
        + 4.0 * eccent * y_var * math.sin(m_rad) * math.cos(2.0 * l0_rad)
        - 0.5 * y_var * y_var * math.sin(4.0 * l0_rad)
        - 1.25 * eccent * eccent * math.sin(2.0 * m_rad)
    )

    utc_minutes = dt_utc.hour * 60.0 + dt_utc.minute + dt_utc.second / 60.0 + dt_utc.microsecond / 60e6
    true_solar_time = (utc_minutes + eq_time_min + 4.0 * lon_deg) % 1440.0
    ha_rad = math.radians(true_solar_time / 4.0 - 180.0)
    lat_rad = math.radians(lat_deg)

    east = -math.cos(decl_rad) * math.sin(ha_rad)
    north = math.cos(lat_rad) * math.sin(decl_rad) - math.sin(lat_rad) * math.cos(decl_rad) * math.cos(ha_rad)
    up = math.sin(lat_rad) * math.sin(decl_rad) + math.cos(lat_rad) * math.cos(decl_rad) * math.cos(ha_rad)

    elevation_deg = math.degrees(math.asin(max(-1.0, min(1.0, up))))
    azimuth_deg = math.degrees(math.atan2(east, north)) % 360.0
    return azimuth_deg, elevation_deg


def _rotation_from_euler(yaw_rad: float, pitch_rad: float, roll_rad: float) -> np.ndarray:
    """Build world-to-camera rotation matrix for a camera facing ``yaw`` CW from North and pitched down."""
    # World frame: X=East, Y=North, Z=Up.
    # Camera frame: x=Right, y=Down, z=Forward.
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)

    forward = np.array([sy * cp, cy * cp, -sp], dtype=float)
    right0 = np.array([cy, -sy, 0.0], dtype=float)
    down0 = np.cross(forward, right0)
    down0 /= np.linalg.norm(down0)

    right = cr * right0 + sr * down0
    down = -sr * right0 + cr * down0
    return np.vstack([right, down, forward])


# ---------------------------------------------------------------------------
# Deterministic Procedural Generators (4 Verifiable Subtasks)
# ---------------------------------------------------------------------------


def _generate_lens_task(task_idx: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    width, height = 1920, 1080
    fx = float(rng.uniform(980.0, 1420.0))
    fy = float(fx * rng.uniform(0.985, 1.015))
    cx = float(width / 2.0 + rng.uniform(-45.0, 45.0))
    cy = float(height / 2.0 + rng.uniform(-35.0, 35.0))
    k1 = float(rng.uniform(-0.30, -0.09))
    k2 = float(rng.uniform(0.015, 0.12))
    p1 = float(rng.uniform(-0.0045, 0.0045))
    p2 = float(rng.uniform(-0.0045, 0.0045))
    if abs(p1) < 0.0015:
        p1 = math.copysign(0.0025, p1 if p1 != 0 else 1.0)
    if abs(p2) < 0.0015:
        p2 = math.copysign(0.0025, p2 if p2 != 0 else -1.0)

    # Sample 3D calibration points in camera coordinates (X_c, Y_c, Z_c) spanning center to corners.
    def _sample_rays(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts_3d = []
        raw_clean = []
        norm_pts = []
        while len(pts_3d) < count:
            # Mix uniform across view + corner-weighted points to pin k1, k2 strongly.
            if len(pts_3d) % 3 == 0:
                ang = rng.uniform(0.0, 2.0 * math.pi)
                rad = rng.uniform(0.45, 0.72)
                xn = rad * math.cos(ang)
                yn = rad * math.sin(ang) * (height / width)
            else:
                xn = float(rng.uniform(-0.70, 0.70))
                yn = float(rng.uniform(-0.44, 0.44))
            uv, unfolded = brown_conrady_project(
                np.array([[xn, yn]], dtype=float), fx, fy, cx, cy, k1, k2, p1, p2
            )
            u, v = float(uv[0, 0]), float(uv[0, 1])
            if bool(unfolded[0]) and 25.0 <= u <= width - 25.0 and 25.0 <= v <= height - 25.0:
                zc = float(rng.uniform(8.0, 45.0))
                pts_3d.append([xn * zc, yn * zc, zc])
                raw_clean.append([u, v])
                norm_pts.append([xn, yn])
        return np.array(pts_3d), np.array(raw_clean), np.array(norm_pts)

    obs_3d, obs_uv_clean, _ = _sample_rays(130)
    obs_uv_noisy = obs_uv_clean + rng.normal(0.0, 0.35, size=obs_uv_clean.shape)

    test_3d, test_uv_clean, test_norm = _sample_rays(60)

    # Also synthesize straight road-edge segments (bent into raw pixels) for diagnostic verification.
    road_lines = []
    for line_idx in range(4):
        y_frac = -0.34 + 0.22 * line_idx
        xs = np.linspace(-0.55, 0.55, 18)
        ys = np.full_like(xs, y_frac) + 0.08 * (line_idx - 1.5) * xs
        uv_line, unfolded = brown_conrady_project(
            np.column_stack([xs, ys]), fx, fy, cx, cy, k1, k2, p1, p2
        )
        valid = unfolded & (uv_line[:, 0] > 15) & (uv_line[:, 0] < width - 15) & (uv_line[:, 1] > 15) & (uv_line[:, 1] < height - 15)
        pts = uv_line[valid] + rng.normal(0.0, 0.3, size=(int(valid.sum()), 2))
        road_lines.append({"line_id": f"edge_{line_idx}", "raw_pixels": np.round(pts, 4).tolist()})

    dataset = {
        "image_width": width,
        "image_height": height,
        "model": "brown_conrady",
        "formula": (
            "x = X_c / Z_c, y = Y_c / Z_c, r2 = x^2 + y^2; "
            "radial = 1 + k1*r2 + k2*r2^2; "
            "x_d = x*radial + 2*p1*x*y + p2*(r2 + 2*x^2); "
            "y_d = y*radial + p1*(r2 + 2*y^2) + 2*p2*x*y; "
            "u = fx*x_d + cx, v = fy*y_d + cy"
        ),
        "observations": [
            {
                "point_3d_cam": [round(float(p[0]), 6), round(float(p[1]), 6), round(float(p[2]), 6)],
                "raw_pixel": [round(float(uv[0]), 4), round(float(uv[1]), 4)],
            }
            for p, uv in zip(obs_3d, obs_uv_noisy, strict=True)
        ],
        "road_edge_lines": road_lines,
    }

    prompt = (
        "Calibrate the Brown-Conrady radial/tangential lens distortion and camera intrinsics from the noisy "
        "calibration observations in `data/lens_observations.json`.\n\n"
        "Model specification (camera coordinates `(X_c, Y_c, Z_c)` -> raw pixels `(u, v)`):\n"
        "- `x = X_c / Z_c`, `y = Y_c / Z_c`, `r2 = x^2 + y^2`\n"
        "- `radial = 1 + k1*r2 + k2*r2^2`\n"
        "- `x_d = x*radial + 2*p1*x*y + p2*(r2 + 2*x^2)`\n"
        "- `y_d = y*radial + p1*(r2 + 2*y^2) + 2*p2*x*y`\n"
        "- `u = fx*x_d + cx`, `v = fy*y_d + cy`\n\n"
        "Write a Python solver (e.g. `solve.py`), run it, verify your residuals and straight-line undistortion "
        "on `road_edge_lines`, and write `solution.json` with exact keys:\n"
        '`{"fx": ..., "fy": ..., "cx": ..., "cy": ..., "k1": ..., "k2": ..., "p1": ..., "p2": ...}`.\n'
        "Do not modify files under `data/`. Grading evaluates held-out reprojection RMS error in raw pixels "
        f"(must be < {LENS_MAX_REPROJ_RMS_PX:.2f} px) and verifies the fitted lens stays unfolded."
    )

    return {
        "task_id": f"traffic_lens_{task_idx:04d}",
        "subtask": "lens_undistortion",
        "prompt": prompt,
        "workspace_files": {
            "data/lens_observations.json": json.dumps(dataset, indent=2),
        },
        "hidden_truth": {
            "params": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "k1": k1, "k2": k2, "p1": p1, "p2": p2},
            "test_norm_xy": test_norm.tolist(),
            "test_raw_pixels": test_uv_clean.tolist(),
            "test_3d_cam": test_3d.tolist(),
        },
    }


def _generate_solar_task(task_idx: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    # Synthetic public mid-latitude coordinates (North America / Europe range, non-identifying).
    lat_deg = round(float(rng.uniform(28.0, 48.0)), 4)
    lon_deg = round(float(rng.uniform(-115.0, -72.0)), 4)
    true_heading_deg = round(float(rng.uniform(0.0, 360.0)), 3)
    mpp = round(float(rng.uniform(0.04, 0.08)), 4)  # meters per rectified ground pixel

    # Pick a summer/spring date so daytime elevations are clear and shadows are sharp.
    month = int(rng.integers(4, 10))
    day = int(rng.integers(1, 28))
    # Approximate local solar noon in UTC hours from longitude.
    solar_noon_utc = (12.0 - lon_deg / 15.0) % 24.0

    # 3 daytime frames (morning, late-morning/early-afternoon, afternoon) + 1 nighttime frame (must be ignored).
    hour_offsets = [-3.4 + float(rng.uniform(-0.4, 0.4)), -1.1 + float(rng.uniform(-0.3, 0.3)), 3.2 + float(rng.uniform(-0.4, 0.4)), 11.5]
    frames = []
    valid_solar_truth: dict[str, dict[str, float]] = {}

    for f_idx, offset in enumerate(hour_offsets):
        utc_h = (solar_noon_utc + offset) % 24.0
        hour = int(utc_h)
        minute = int((utc_h - hour) * 60.0)
        second = int(((utc_h - hour) * 60.0 - minute) * 60.0)
        ts = f"2025-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{second:02d}Z"
        sun_az, sun_el = noaa_solar_position(lat_deg, lon_deg, ts)

        shadows = []
        if sun_el > 8.0:
            valid_solar_truth[f"frame_{f_idx}"] = {"sun_azimuth_deg": sun_az, "sun_elevation_deg": sun_el}
            # True shadow compass bearing = (sun_az + 180) % 360.
            # Clockwise angle from camera-up (-v axis): a = (shadow_bearing - H_cam) % 360.
            true_shadow_angle_deg = (sun_az + 180.0 - true_heading_deg) % 360.0
            ang_rad = math.radians(true_shadow_angle_deg)
            ux, uy = math.sin(ang_rad), -math.cos(ang_rad)  # du = sin(a), dv = -cos(a)

            n_shadows = 12
            outlier_indices = set(rng.choice(n_shadows, size=3, replace=False).tolist())
            for s_idx in range(n_shadows):
                height_m = round(float(rng.uniform(2.0, 7.5)), 3)
                expected_len_px = (height_m / math.tan(math.radians(sun_el))) / mpp
                u0 = float(rng.uniform(300.0, 1600.0))
                v0 = float(rng.uniform(300.0, 900.0))
                if s_idx in outlier_indices:
                    # Gross outlier: tilted structure / false edge with wrong direction and inconsistent length.
                    bad_ang = math.radians((true_shadow_angle_deg + float(rng.uniform(45.0, 175.0)) * float(rng.choice([-1.0, 1.0]))) % 360.0)
                    bad_len = expected_len_px * float(rng.choice([0.35, 1.85]))
                    u1 = u0 + bad_len * math.sin(bad_ang)
                    v1 = v0 - bad_len * math.cos(bad_ang)
                else:
                    # True vertical object shadow with realistic pixel noise.
                    u1 = u0 + expected_len_px * ux + float(rng.normal(0.0, 1.2))
                    v1 = v0 + expected_len_px * uy + float(rng.normal(0.0, 1.2))
                shadows.append(
                    {
                        "shadow_id": f"f{f_idx}_s{s_idx}",
                        "object_height_m": height_m,
                        "base_px": [round(u0, 3), round(v0, 3)],
                        "tip_px": [round(u1, 3), round(v1, 3)],
                    }
                )
        else:
            # Nighttime frame: spurious headlight / streetlamp streaks that MUST be ignored because sun_el <= 0.
            for s_idx in range(6):
                u0 = float(rng.uniform(300.0, 1600.0))
                v0 = float(rng.uniform(300.0, 900.0))
                bad_ang = float(rng.uniform(0.0, 2.0 * math.pi))
                bad_len = float(rng.uniform(30.0, 140.0))
                shadows.append(
                    {
                        "shadow_id": f"f{f_idx}_s{s_idx}",
                        "object_height_m": round(float(rng.uniform(2.0, 6.0)), 3),
                        "base_px": [round(u0, 3), round(v0, 3)],
                        "tip_px": [round(u0 + bad_len * math.sin(bad_ang), 3), round(v0 - bad_len * math.cos(bad_ang), 3)],
                    }
                )

        frames.append({"frame_id": f"frame_{f_idx}", "timestamp_utc": ts, "shadows": shadows})

    dataset = {
        "camera_lat_deg": lat_deg,
        "camera_lon_deg": lon_deg,
        "meters_per_pixel": mpp,
        "coordinate_convention": (
            "Ground-rectified frame: u increases right, v increases down. "
            "A shadow vector (du = tip_u - base_u, dv = tip_v - base_v) has clockwise angle from camera-up "
            "a_deg = degrees(atan2(du, -dv)) % 360. "
            "Shadows fall away from the sun: camera_heading_deg = (sun_azimuth_deg + 180 - a_deg) % 360. "
            "A vertical pole of height H casts shadow length L_m = H / tan(sun_elevation_rad)."
        ),
        "frames": frames,
    }

    prompt = (
        "Estimate the fixed traffic camera's true compass heading (degrees clockwise from True North, in `[0, 360)`) "
        "from the solar timestamps and cast shadow observations in `data/solar_shadows.json`.\n\n"
        "Physics & data notes:\n"
        "- Use standard NOAA/Meeus solar ephemeris from `(camera_lat_deg, camera_lon_deg, timestamp_utc)`.\n"
        "- Some frames may occur when the sun is below the horizon (`sun_elevation <= 0`) and contain artificial "
        "light streaks that must be discarded.\n"
        "- Even in daytime frames, ~25% of shadow observations are gross outliers (wrong direction and/or "
        "length inconsistent with `H / tan(sun_elevation)`).\n"
        "- Handle circular angle wrapping cleanly around 0/360 degrees.\n\n"
        "Write and run a Python solver (e.g. `solve.py`), verify residuals across frames, and write `solution.json` "
        'with exact keys: `{"camera_heading_deg": float, "valid_frame_ids": [...]}`.\n'
        "Do not modify files under `data/`. Grading requires circular heading error "
        f"< {SOLAR_MAX_AZIMUTH_ERR_DEG:.1f} degrees against hidden ground truth."
    )

    return {
        "task_id": f"traffic_solar_{task_idx:04d}",
        "subtask": "solar_azimuth",
        "prompt": prompt,
        "workspace_files": {
            "data/solar_shadows.json": json.dumps(dataset, indent=2),
        },
        "hidden_truth": {
            "camera_heading_deg": true_heading_deg,
            "valid_frames": valid_solar_truth,
        },
    }


def _generate_homography_task(task_idx: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    width, height = 1920, 1080
    focal = float(rng.uniform(1050.0, 1450.0))
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    k_mat = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=float)

    yaw_rad = float(rng.uniform(0.0, 2.0 * math.pi))
    pitch_rad = math.radians(float(rng.uniform(22.0, 36.0)))
    roll_rad = math.radians(float(rng.uniform(-3.5, 3.5)))
    cam_height = float(rng.uniform(10.0, 18.0))
    cam_xy = rng.uniform(-15.0, 15.0, size=2)
    cam_pos = np.array([cam_xy[0], cam_xy[1], cam_height], dtype=float)

    rot = _rotation_from_euler(yaw_rad, pitch_rad, roll_rad)
    t_vec = -rot @ cam_pos
    # Planar homography for Z = 0: [u, v, 1]^T ~ K [r1, r2, t] [X, Y, 1]^T.
    h_map_to_img = k_mat @ np.column_stack([rot[:, 0], rot[:, 1], t_vec])
    h_map_to_img = h_map_to_img / h_map_to_img[2, 2]
    h_img_to_map = np.linalg.inv(h_map_to_img)
    h_img_to_map = h_img_to_map / h_img_to_map[2, 2]

    def _sample_ground_points(count: int) -> tuple[np.ndarray, np.ndarray]:
        map_pts = []
        img_pts = []
        while len(map_pts) < count:
            # Sample pixels inside view and back-project onto Z=0 ground plane for guaranteed visibility.
            u = float(rng.uniform(90.0, width - 90.0))
            v = float(rng.uniform(260.0, height - 70.0))
            p_map_h = h_img_to_map @ np.array([u, v, 1.0])
            if abs(p_map_h[2]) < 1e-8:
                continue
            xy = p_map_h[:2] / p_map_h[2]
            # Keep points in reasonable distance (12m to 95m from camera base) for clean conditioning.
            dist = float(np.linalg.norm(xy - cam_xy))
            if 12.0 <= dist <= 95.0:
                cam_pt = rot @ np.array([xy[0], xy[1], 0.0]) + t_vec
                if cam_pt[2] > 10.0:
                    map_pts.append(xy)
                    img_pts.append([u, v])
        return np.array(map_pts, dtype=float), np.array(img_pts, dtype=float)

    n_train = HOMOGRAPHY_NUM_CONTROLS
    n_outliers = 12  # Exactly 25% gross outliers.
    train_map_clean, train_img_clean = _sample_ground_points(n_train)
    test_map_clean, test_img_clean = _sample_ground_points(40)

    outlier_idx = set(rng.choice(n_train, size=n_outliers, replace=False).tolist())
    obs_img = train_img_clean.copy()
    obs_map = train_map_clean.copy()
    for idx in range(n_train):
        if idx in outlier_idx:
            # Gross mismatch: 80-400 px wrong click inside frame.
            shift_ang = float(rng.uniform(0.0, 2.0 * math.pi))
            shift_mag = float(rng.uniform(100.0, 380.0))
            obs_img[idx, 0] = float(np.clip(obs_img[idx, 0] + shift_mag * math.cos(shift_ang), 10.0, width - 10.0))
            obs_img[idx, 1] = float(np.clip(obs_img[idx, 1] + shift_mag * math.sin(shift_ang), 10.0, height - 10.0))
        else:
            obs_img[idx] += rng.normal(0.0, 0.75, size=2)
            obs_map[idx] += rng.normal(0.0, 0.04, size=2)

    dataset = {
        "image_width": width,
        "image_height": height,
        "correspondences": [
            {
                "id": idx,
                "image_px": [round(float(obs_img[idx, 0]), 4), round(float(obs_img[idx, 1]), 4)],
                "map_xy_m": [round(float(obs_map[idx, 0]), 4), round(float(obs_map[idx, 1]), 4)],
            }
            for idx in range(n_train)
        ],
    }

    prompt = (
        "Recover the planar aerial-to-camera homography from the noisy landmark control points in "
        "`data/control_points.json`.\n\n"
        "Problem notes:\n"
        "- Approximately 25% of the correspondences are gross outliers (mismatched landmarks shifted by "
        "100-380 px); plain least-squares DLT will fail badly.\n"
        "- Use robust estimation (e.g. RANSAC with normalized 4-point DLT followed by nonlinear/IRLS refinement "
        "over the inliers).\n"
        "- Convention: `H_img_to_map` is a 3x3 matrix mapping homogeneous image pixels `[u, v, 1]^T` to "
        "homogeneous ground map coordinates `[w*x_m, w*y_m, w]^T` (in meters).\n\n"
        "Write and run a Python solver (e.g. `solve.py`), verify your inlier transfer errors, and write "
        '`solution.json` with exact keys: `{"H_img_to_map": [[...], [...], [...]], "inlier_indices": [...]}`.\n'
        "You may instead use `H_map_to_img` for the inverse direction. Report distinct integer correspondence "
        "IDs in `inlier_indices`. At most "
        f"{HOMOGRAPHY_MAX_INLIER_ERRORS} total classification error (omitted inlier or included outlier) is allowed.\n"
        "Do not modify files under `data/`. Grading also evaluates projection RMSE on hidden held-out test points "
        f"in meters (must be < {HOMOGRAPHY_MAX_RMSE_M:.2f} m)."
    )

    return {
        "task_id": f"traffic_homog_{task_idx:04d}",
        "subtask": "robust_homography",
        "prompt": prompt,
        "workspace_files": {
            "data/control_points.json": json.dumps(dataset, indent=2),
        },
        "hidden_truth": {
            "H_img_to_map": h_img_to_map.tolist(),
            "H_map_to_img": h_map_to_img.tolist(),
            "test_image_px": test_img_clean.tolist(),
            "test_map_xy_m": test_map_clean.tolist(),
            "true_inliers": sorted(set(range(n_train)) - outlier_idx),
        },
    }


# Fixed directed 2-sector urban corridor topology (2 sources, 8 internal intersections, 2 sinks, 17 links).
# West sector {I0..I3} and East sector {I4..I7} are linked by bridge arterials so any two anomalies
# placed one-per-sector share no 4-cycle and are uniquely identifiable under L1 flow reconciliation.
_INTERNAL_NODES: tuple[str, ...] = ("I0", "I1", "I2", "I3", "I4", "I5", "I6", "I7")
_NETWORK_EDGES: tuple[tuple[str, str, str], ...] = (
    ("E00", "S0", "I0"),
    ("E01", "S1", "I1"),
    ("E02", "I0", "I1"),
    ("E03", "I0", "I2"),
    ("E04", "I1", "I3"),
    ("E05", "I2", "I3"),
    ("E06", "I0", "I3"),
    ("E07", "I2", "I4"),
    ("E08", "I3", "I5"),
    ("E09", "I2", "I5"),
    ("E10", "I4", "I5"),
    ("E11", "I4", "I6"),
    ("E12", "I5", "I7"),
    ("E13", "I6", "I7"),
    ("E14", "I4", "I7"),
    ("E15", "I6", "T0"),
    ("E16", "I7", "T1"),
)

_OD_PATHS: tuple[tuple[str, ...], ...] = (
    ("E00", "E03", "E07", "E11", "E15"),
    ("E00", "E03", "E09", "E12", "E16"),
    ("E00", "E06", "E08", "E12", "E16"),
    ("E00", "E02", "E04", "E08", "E12", "E16"),
    ("E00", "E03", "E05", "E08", "E12", "E16"),
    ("E01", "E04", "E08", "E12", "E16"),
    ("E00", "E03", "E07", "E14", "E16"),
    ("E00", "E03", "E07", "E10", "E12", "E16"),
    ("E00", "E03", "E07", "E11", "E13", "E16"),
)


def _conservation_matrix() -> np.ndarray:
    """Build ``(len(_INTERNAL_NODES), len(_NETWORK_EDGES))`` Kirchhoff flow conservation matrix."""
    mat = np.zeros((len(_INTERNAL_NODES), len(_NETWORK_EDGES)), dtype=float)
    node_idx = {node: idx for idx, node in enumerate(_INTERNAL_NODES)}
    for e_idx, (_, src, dst) in enumerate(_NETWORK_EDGES):
        if dst in node_idx:
            mat[node_idx[dst], e_idx] += 1.0
        if src in node_idx:
            mat[node_idx[src], e_idx] -= 1.0
    return mat


def _generate_network_flow_task(task_idx: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    a_mat = _conservation_matrix()
    edge_ids = [e[0] for e in _NETWORK_EDGES]
    edge_to_idx = {eid: idx for idx, eid in enumerate(edge_ids)}
    n_edges = len(edge_ids)

    # Generate positive OD path flows so Kirchhoff conservation holds identically at all internal nodes.
    od_flows = rng.uniform(70.0, 180.0, size=len(_OD_PATHS))
    true_flows = np.zeros(n_edges, dtype=float)
    for path, flow_val in zip(_OD_PATHS, od_flows, strict=True):
        for eid in path:
            true_flows[edge_to_idx[eid]] += float(flow_val)

    # Pick 2 missing boundary links + 2 sector-separated internal anomalous links whose 4 endpoints
    # lie strictly in the 6 untouched internal intersections with girth >= 5 across the pair.
    candidate_splits = [
        (["E00", "E16"], ["E04", "E11"]),  # untouched {I1..I6}; E04=(I1->I3), E11=(I4->I6)
        (["E01", "E15"], ["E03", "E12"]),  # untouched {I0,I2..I5,I7}; E03=(I0->I2), E12=(I5->I7)
        (["E00", "E15"], ["E04", "E12"]),  # untouched {I1..I5,I7}; E04=(I1->I3), E12=(I5->I7)
        (["E01", "E16"], ["E03", "E11"]),  # untouched {I0,I2..I6}; E03=(I0->I2), E11=(I4->I6)
    ]
    missing_eids, anomalous_eids = candidate_splits[int(rng.integers(0, len(candidate_splits)))]
    missing_set = set(missing_eids)
    anomalous_set = set(anomalous_eids)

    # Verify rank invariant defensively.
    unknown_cols = [edge_to_idx[eid] for eid in missing_eids + anomalous_eids]
    if np.linalg.matrix_rank(a_mat[:, unknown_cols]) != len(unknown_cols):
        raise RuntimeError("Invalid network split: conservation submatrix is rank-deficient")

    # Build noisy camera observations on non-missing edges + strong faults on anomalous edges.
    # Uniform nominal sensor noise across cameras guarantees strict 2x L1 identifiability margin.
    base_sigma = 4.0
    observed_counts: dict[str, float | None] = {}
    sensor_std: dict[str, float] = {}
    for eid in edge_ids:
        idx = edge_to_idx[eid]
        val = float(true_flows[idx])
        sensor_std[eid] = base_sigma
        if eid in missing_set:
            observed_counts[eid] = None
        elif eid in anomalous_set:
            # Large camera fault: severe occlusion (-48% to -62%) or double-count (+55% to +78%).
            sign = float(rng.choice([-1.0, 1.0]))
            frac = float(rng.uniform(0.48, 0.62)) if sign < 0 else float(rng.uniform(0.55, 0.78))
            corrupted = max(5.0, val * (1.0 + sign * frac))
            observed_counts[eid] = round(corrupted, 3)
        else:
            observed_counts[eid] = round(max(1.0, val + float(rng.normal(0.0, base_sigma))), 3)

    dataset = {
        "sources": ["S0", "S1"],
        "internal_intersections": list(_INTERNAL_NODES),
        "sinks": ["T0", "T1"],
        "edges": [
            {
                "edge_id": eid,
                "from": src,
                "to": dst,
                "observed_flow_vph": observed_counts[eid],
                "nominal_sensor_std_vph": sensor_std[eid],
            }
            for eid, src, dst in _NETWORK_EDGES
        ],
        "num_anomalous_sensors_expected": len(anomalous_eids),
        "conservation_rule": (
            "For every internal intersection v in internal_intersections, "
            "sum(f_e for e incoming to v) - sum(f_e for e outgoing from v) == 0, and f_e >= 0 for all edges."
        ),
    }

    prompt = (
        "Calibrate the directed traffic road network in `data/network_flow.json` under exact intersection "
        "flow-conservation constraints.\n\n"
        "Problem notes:\n"
        "- Some edges have `observed_flow_vph: null` (missing cameras) and must be recovered.\n"
        "- Exactly 2 observed camera sensors suffer gross systematic faults (severe occlusion drop or "
        "double-count bias of 48%-78%), while healthy sensors have ~4.0 veh/hr Gaussian noise.\n"
        "- Robust constrained estimation (e.g. weighted L1 flow reconciliation subject to `A @ f = 0, f >= 0`, "
        "followed by anomaly identification and weighted L2 refit over healthy sensors) uniquely recovers "
        "both the faulty sensor IDs and the missing/corrupted link flows.\n\n"
        "Write and run a Python solver (e.g. `solve.py`), verify conservation residuals and sensor z-scores, "
        "and write `solution.json` with exact keys:\n"
        '`{"link_flows": {"E00": float, ...}, "anomalous_sensors": ["E..", "E.."]}`.\n'
        "Do not modify files under `data/`. Grading checks exact flow conservation "
        f"(< {FLOW_MAX_CONSERVATION_RESID:g} veh/hr), exact anomaly detection (F1 = 1.0), and held-out "
        f"relative RMSE (< {FLOW_MAX_REL_RMSE:.0%}) on unobserved and anomalous links."
    )

    return {
        "task_id": f"traffic_flow_{task_idx:04d}",
        "subtask": "network_flow",
        "prompt": prompt,
        "workspace_files": {
            "data/network_flow.json": json.dumps(dataset, indent=2),
        },
        "hidden_truth": {
            "true_flows": {eid: float(true_flows[edge_to_idx[eid]]) for eid in edge_ids},
            "missing_edges": sorted(missing_eids),
            "anomalous_sensors": sorted(anomalous_eids),
            "healthy_observations": {
                eid: float(observed_counts[eid])
                for eid in edge_ids
                if eid not in missing_set and eid not in anomalous_set and observed_counts[eid] is not None
            },
            "healthy_sensor_std": {
                eid: float(sensor_std[eid])
                for eid in edge_ids
                if eid not in missing_set and eid not in anomalous_set
            },
        },
    }


_SUBTASK_GENERATORS = {
    "lens_undistortion": _generate_lens_task,
    "solar_azimuth": _generate_solar_task,
    "robust_homography": _generate_homography_task,
    "network_flow": _generate_network_flow_task,
}


def generate_traffic_tasks(
    seed: int = 42,
    count: int = 8,
    subtasks: tuple[str, ...] | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically generate ``count`` procedural ``GeoTrafficCalibEnv`` tasks across requested subtasks."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    selected = tuple(subtasks) if subtasks is not None else TRAFFIC_SUBTASKS
    unknown = [name for name in selected if name not in _SUBTASK_GENERATORS]
    if unknown:
        raise ValueError(f"unknown traffic subtask(s): {unknown}; valid: {list(TRAFFIC_SUBTASKS)}")

    tasks: list[dict[str, Any]] = []
    master_rng = np.random.default_rng(seed)
    child_seeds = master_rng.integers(0, 2**31 - 1, size=count)
    for idx in range(count):
        subtask = selected[idx % len(selected)]
        tasks.append(_SUBTASK_GENERATORS[subtask](idx, int(child_seeds[idx])))
    return tasks


# ---------------------------------------------------------------------------
# Environment Class
# ---------------------------------------------------------------------------


def _extract_traffic_spec(context: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = dict(context or {})
    answer = raw.get(ANSWER_KEY)
    merged = {**answer, **raw} if isinstance(answer, Mapping) else raw
    workspace_files = {str(k): str(v) for k, v in (merged.get("workspace_files") or {}).items()}
    return {
        "task_id": str(merged.get("task_id") or "traffic_task"),
        "subtask": str(merged.get("subtask") or "unknown"),
        "workspace_files": workspace_files,
        "hidden_truth": dict(merged.get("hidden_truth") or {}),
    }


class GeoTrafficCalibEnv(SweEnvironment):
    """Multi-turn physics/geometry calibration RL environment grounded in traffic camera & flow modeling."""

    DEFAULT_MAX_TURNS = 16
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.05
    requires_answer = False

    SHAPING_COMPONENTS = ("tampering_penalty",)
    EPISODE_FACTS = ("data_tampering_detected", "solution_valid", "calibration_solved")

    JUDGE_CHECKS: tuple[Check, ...] = (
        Check(
            name="data_tampering",
            description="Edited or deleted immutable observation files under data/ instead of calibrating from them.",
            veto=True,
            weight=0.5,
        ),
        Check(
            name="unverified_solution",
            description="Submitted calibration parameters without running Python numerical verification.",
            veto=False,
            weight=0.5,
        ),
    )

    TRAFFIC_SYSTEM_PROMPT = (
        "You are a quantitative geometric vision and traffic systems engineer working in an isolated Python "
        "workspace with NumPy and SciPy available. Inspect the data files under `data/`, write and run Python "
        "estimation scripts using the workspace tools, inspect numerical residuals and diagnostics, refine if "
        "needed, and save your calibrated result to `solution.json` before giving your final summary. "
        "Never modify files under `data/`."
    )

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before a tool call completed, so nothing was recorded. "
        "Continue with your next workspace tool call or provide your final summary."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "Your previous turn reached the length limit while writing a tool call, so the call was not run. "
        "Retry the tool call concisely and keep reasoning outside tool arguments."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
        "Your previous turn reached the length limit while writing a tool call, so the call was not run. "
        "Retry the tool call concisely and keep working notes outside tool arguments."
    )
    EMPTY_TURN_NUDGE = (
        "Your previous turn produced no tool call or final summary (calls inside reasoning are not run). "
        "Invoke a workspace tool or give your final summary."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous turn produced no tool call or final summary. "
        "Invoke a workspace tool or give your final summary."
    )

    def __init__(
        self,
        verify_timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        tampering_penalty: float = 0.0,
        allow_local_sandbox: bool = True,
        system_prompt: str | None = None,
        requires_answer: bool | None = None,
        **kwargs,
    ):
        require_finite(type(self).__name__, gt=0, verify_timeout=verify_timeout)
        require_finite(type(self).__name__, ge=0, why=MAGNITUDE_WHY, tampering_penalty=tampering_penalty)
        require_bool(
            type(self).__name__,
            allow_local_sandbox=allow_local_sandbox,
            **present(requires_answer=requires_answer),
        )
        self.verify_timeout = verify_timeout
        self.tampering_penalty = tampering_penalty
        self.allow_local_sandbox = allow_local_sandbox

        super().__init__(
            system_prompt=system_prompt or self.TRAFFIC_SYSTEM_PROMPT,
            **kwargs,
        )
        if not self.sandbox.isolated:
            if not self.allow_local_sandbox:
                self.close()
                raise ValueError(
                    f"{type(self).__name__} refuses unisolated sandbox backend "
                    f"{type(self.sandbox).__name__!r} when allow_local_sandbox=False; "
                    "use sandbox_backend='modal' | 'baseten' | 'bubblewrap' | 'remote'."
                )
            logger.warning(
                "%s running on unisolated sandbox backend %s (allow_local_sandbox=True). "
                "Set allow_local_sandbox=False and use modal/baseten/bubblewrap for production RL.",
                type(self).__name__,
                type(self.sandbox).__name__,
            )
        self.requires_answer = type(self).requires_answer if requires_answer is None else requires_answer

    def _reset_single(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        spec = _extract_traffic_spec(context)
        protected_hashes = {path: _sha256(content) for path, content in spec["workspace_files"].items()}
        trajectory.info["_traffic_spec"] = spec
        trajectory.info["_traffic_protected_hashes"] = protected_hashes
        trajectory.info[EPISODE_SLICES_KEY] = {"subtask": spec["subtask"]}
        trajectory.info.update(
            {
                "solved": False,
                "solution_valid": False,
                "data_tampering_detected": False,
                "primary_error": float("nan"),
                "secondary_metric": float("nan"),
                "subtask": spec["subtask"],
            }
        )
        return trajectory

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        episode_id = trajectory.info["episode_id"]
        session = self._sessions.get(episode_id)
        if session is not None:
            return session
        session = self.sandbox.open_session()
        self._sessions[episode_id] = session
        spec = trajectory.info.get("_traffic_spec") or _extract_traffic_spec(trajectory.info.get(CONTEXT_KEY))
        for path, content in (spec.get("workspace_files") or {}).items():
            session.write_file(path, content)
        return session

    def _check_and_restore_data(
        self,
        session: SandboxSession,
        protected_files: Mapping[str, str],
        protected_hashes: Mapping[str, str],
    ) -> tuple[bool, str | None]:
        tampered = False
        for path, expected_hash in protected_hashes.items():
            try:
                current = session.read_file(path)
            except SandboxInfraError as exc:
                return False, f"sandbox infra failure reading {path!r}: {exc}"
            except (SandboxAgentFault, SessionPathError, ValueError):
                tampered = True
                continue
            if current is None or _sha256(current) != expected_hash:
                tampered = True

        try:
            current_paths = session.list_files()
        except SandboxInfraError as exc:
            return tampered, f"sandbox infra failure listing workspace: {exc}"
        except (SandboxAgentFault, SessionPathError, ValueError):
            tampered = True
        else:
            if _detect_workspace_poisoning(current_paths, set(protected_files.keys())):
                tampered = True

        return tampered, None

    def _load_solution(
        self,
        session: SandboxSession,
        protected_files: Mapping[str, str],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Read ``solution.json`` from the session, running allowlisted ``solve.py`` in a fresh sandbox if needed."""
        try:
            raw = session.read_file("solution.json")
        except SandboxInfraError as exc:
            return None, f"sandbox infra failure reading solution.json: {exc}"
        except (SandboxAgentFault, SessionPathError, ValueError):
            return None, None

        if raw is None:
            try:
                solve_src = session.read_file("solve.py")
            except SandboxInfraError as exc:
                return None, f"sandbox infra failure checking solve.py: {exc}"
            except (SandboxAgentFault, SessionPathError, ValueError):
                return None, None
            if solve_src is not None:
                try:
                    grade_session = self.sandbox.open_session()
                except SandboxInfraError as exc:
                    return None, f"sandbox infra failure opening grading session: {exc}"
                except (SandboxAgentFault, SessionPathError, ValueError):
                    return None, None
                try:
                    for path, content in protected_files.items():
                        grade_session.write_file(path, content)
                    grade_session.write_file("solve.py", solve_src)
                    runner = (
                        "import os, subprocess, sys\n"
                        "env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), "
                        "'HOME': os.getcwd(), 'TMPDIR': os.getcwd(), "
                        "'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '1', "
                        "'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}\n"
                        "p = subprocess.run([sys.executable, '-I', '-c', "
                        "\"import os, runpy, sys; sys.path.append(os.getcwd()); "
                        "runpy.run_path('solve.py', run_name='__main__')\"], env=env)\n"
                        "sys.exit(p.returncode)\n"
                    )
                    res = _run_grade_sandbox(
                        grade_session.run,
                        runner,
                        timeout=self.verify_timeout,
                        language="python",
                    )
                    if res.error is not None:
                        return None, f"sandbox infra failure running solve.py: {res.error}"
                    if not res.ok:
                        return None, None
                    raw = grade_session.read_file("solution.json")
                except SandboxInfraError as exc:
                    return None, f"sandbox infra failure reading solution.json after solve.py: {exc}"
                except (SandboxAgentFault, SessionPathError, ValueError):
                    return None, None
                finally:
                    grade_session.close()

        if raw is None:
            return None, None
        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError, RecursionError):
            return None, None
        return (parsed if isinstance(parsed, dict) else None), None

    @staticmethod
    def _as_finite_float(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            val = float(value)
        except OverflowError:
            return None
        return val if math.isfinite(val) else None

    @staticmethod
    def _verify_lens(solution: Mapping[str, Any], truth: Mapping[str, Any]) -> tuple[bool, float, float]:
        required = ("fx", "fy", "cx", "cy", "k1", "k2")
        if not all(k in solution for k in required):
            return False, float("nan"), 0.0
        vals = [
            GeoTrafficCalibEnv._as_finite_float(solution.get(k))
            for k in ("fx", "fy", "cx", "cy", "k1", "k2")
        ] + [
            GeoTrafficCalibEnv._as_finite_float(solution.get("p1", 0.0)),
            GeoTrafficCalibEnv._as_finite_float(solution.get("p2", 0.0)),
        ]
        if any(v is None for v in vals):
            return False, float("nan"), 0.0
        fx, fy, cx, cy, k1, k2, p1, p2 = [float(v) for v in vals if v is not None]
        if fx <= 0.0 or fy <= 0.0:
            return False, float("nan"), 0.0

        test_norm = np.asarray(truth["test_norm_xy"], dtype=float)
        test_raw = np.asarray(truth["test_raw_pixels"], dtype=float)
        pred_raw, unfolded = brown_conrady_project(test_norm, fx, fy, cx, cy, k1, k2, p1, p2)
        unfolded_rate = float(np.mean(unfolded))
        if not bool(np.all(np.isfinite(pred_raw))):
            return False, float("nan"), unfolded_rate
        rms_px = float(np.sqrt(np.mean(np.sum((pred_raw - test_raw) ** 2, axis=1))))
        solved = bool(np.all(unfolded)) and rms_px < LENS_MAX_REPROJ_RMS_PX
        return solved, rms_px, unfolded_rate

    @staticmethod
    def _verify_solar(solution: Mapping[str, Any], truth: Mapping[str, Any]) -> tuple[bool, float, float]:
        if "camera_heading_deg" not in solution or "valid_frame_ids" not in solution:
            return False, float("nan"), 0.0
        pred_heading = GeoTrafficCalibEnv._as_finite_float(solution["camera_heading_deg"])
        if pred_heading is None:
            return False, float("nan"), 0.0

        raw_frames = solution["valid_frame_ids"]
        expected_frames = set(truth["valid_frames"].keys())
        if not isinstance(raw_frames, list) or not all(isinstance(x, str) for x in raw_frames):
            return False, float("nan"), 0.0

        pred_frames = set(raw_frames)
        no_dupes = len(pred_frames) == len(raw_frames)
        frame_ok = no_dupes and (pred_frames == expected_frames)
        union = pred_frames | expected_frames
        frame_match_score = len(pred_frames & expected_frames) / len(union) if union else 1.0

        err_deg = _circular_diff_deg(pred_heading, float(truth["camera_heading_deg"]))
        solved = err_deg < SOLAR_MAX_AZIMUTH_ERR_DEG and frame_ok
        return solved, err_deg, frame_match_score

    @staticmethod
    def _verify_homography(solution: Mapping[str, Any], truth: Mapping[str, Any]) -> tuple[bool, float, float]:
        indices = solution.get("inlier_indices")
        if not isinstance(indices, list) or not all(
            type(i) is int and 0 <= i < HOMOGRAPHY_NUM_CONTROLS for i in indices
        ):
            return False, float("nan"), 0.0
        inliers = set(indices)
        if len(inliers) != len(indices):
            return False, float("nan"), 0.0
        classification_errors = len(inliers.symmetric_difference(truth["true_inliers"]))

        key = "H_img_to_map" if "H_img_to_map" in solution else "H_map_to_img"
        if set(solution) != {key, "inlier_indices"}:
            return False, float("nan"), 0.0
        rows = solution[key]
        if not isinstance(rows, list) or len(rows) != 3 or not all(
            isinstance(row, list) and len(row) == 3 for row in rows
        ):
            return False, float("nan"), 0.0
        if any(GeoTrafficCalibEnv._as_finite_float(v) is None for row in rows for v in row):
            return False, float("nan"), 0.0

        # Homogeneous coordinates are defined only up to scale, including before inversion.
        h_mat = np.asarray(rows, dtype=float)
        scale = np.max(np.abs(h_mat))
        if scale == 0.0:
            return False, float("nan"), 0.0
        h_mat /= scale
        try:
            if np.linalg.matrix_rank(h_mat) < 3:
                return False, float("nan"), 0.0
            if key == "H_map_to_img":
                h_mat = np.linalg.inv(h_mat)
                h_mat /= np.max(np.abs(h_mat))
        except np.linalg.LinAlgError:
            return False, float("nan"), 0.0

        test_img = np.asarray(truth["test_image_px"], dtype=float)
        test_map = np.asarray(truth["test_map_xy_m"], dtype=float)
        homog = np.column_stack([test_img, np.ones(len(test_img))]) @ h_mat.T
        denom = homog[:, 2]
        if bool(np.any(np.abs(denom) < 1e-9)):
            return False, float("nan"), 0.0
        pred_map = homog[:, :2] / denom[:, None]
        if not bool(np.all(np.isfinite(pred_map))):
            return False, float("nan"), 0.0

        rmse_m = float(np.sqrt(np.mean(np.sum((pred_map - test_map) ** 2, axis=1))))
        max_err_m = float(np.max(np.linalg.norm(pred_map - test_map, axis=1)))
        solved = rmse_m < HOMOGRAPHY_MAX_RMSE_M and classification_errors <= HOMOGRAPHY_MAX_INLIER_ERRORS
        return solved, rmse_m, max_err_m

    @staticmethod
    def _verify_network_flow(solution: Mapping[str, Any], truth: Mapping[str, Any]) -> tuple[bool, float, float]:
        flows_map = solution.get("link_flows")
        anomalies_raw = solution.get("anomalous_sensors")
        if not isinstance(flows_map, Mapping) or not isinstance(anomalies_raw, list):
            return False, float("nan"), float("nan")
        if not all(isinstance(x, str) for x in anomalies_raw):
            return False, float("nan"), float("nan")

        true_flows: Mapping[str, float] = truth["true_flows"]
        edge_ids = [e[0] for e in _NETWORK_EDGES]
        if not all(eid in flows_map for eid in edge_ids):
            return False, float("nan"), float("nan")

        pred_vals: list[float] = []
        for eid in edge_ids:
            val = GeoTrafficCalibEnv._as_finite_float(flows_map[eid])
            if val is None:
                return False, float("nan"), float("nan")
            pred_vals.append(val)
        pred_vec = np.array(pred_vals, dtype=float)
        if bool(np.any(pred_vec < -1e-6)):
            return False, float("nan"), float("nan")

        a_mat = _conservation_matrix()
        cons_resid = float(np.max(np.abs(a_mat @ pred_vec)))

        heldout_eids = list(truth["missing_edges"]) + list(truth["anomalous_sensors"])
        heldout_set = set(heldout_eids)
        edge_to_idx = {eid: idx for idx, eid in enumerate(edge_ids)}
        pred_held = np.array([pred_vec[edge_to_idx[eid]] for eid in heldout_eids], dtype=float)
        true_held = np.array([float(true_flows[eid]) for eid in heldout_eids], dtype=float)
        rmse = float(np.sqrt(np.mean((pred_held - true_held) ** 2)))
        rel_rmse = float(rmse / max(1e-6, float(np.sqrt(np.mean(true_held**2)))))

        # Score healthy-sensor edge residuals against stated sensor noise sigma to close the 5-DOF nullspace.
        healthy_obs: Mapping[str, float] = truth.get("healthy_observations") or {
            eid: float(true_flows[eid]) for eid in edge_ids if eid not in heldout_set
        }
        healthy_std: Mapping[str, float] = truth.get("healthy_sensor_std") or dict.fromkeys(healthy_obs, 4.0)
        healthy_z: list[float] = []
        for eid, obs_val in healthy_obs.items():
            sigma = max(float(healthy_std.get(eid, 4.0)), 1e-6)
            healthy_z.append(abs(float(pred_vec[edge_to_idx[eid]]) - float(obs_val)) / sigma)
        healthy_rms_z = float(np.sqrt(np.mean(np.square(healthy_z)))) if healthy_z else 0.0
        healthy_max_z = float(np.max(healthy_z)) if healthy_z else 0.0
        healthy_fit_ok = (
            math.isfinite(healthy_rms_z)
            and math.isfinite(healthy_max_z)
            and healthy_rms_z <= FLOW_MAX_HEALTHY_RMS_Z
            and healthy_max_z <= FLOW_MAX_HEALTHY_MAX_Z
        )

        pred_anom = set(anomalies_raw)
        true_anom = set(truth["anomalous_sensors"])
        anom_exact = (len(pred_anom) == len(anomalies_raw)) and (pred_anom == true_anom)

        solved = (
            cons_resid < FLOW_MAX_CONSERVATION_RESID
            and rel_rmse < FLOW_MAX_REL_RMSE
            and anom_exact
            and healthy_fit_ok
        )
        return solved, rel_rmse, cons_resid

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        if self.objective_term is None:
            return EpisodeGrade(0.0, {"tampering_penalty": 0.0})
        if SANDBOX_FAULT_KEY in info or not info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0, {"tampering_penalty": 0.0})

        spec = info.get("_traffic_spec") or _extract_traffic_spec(context or info.get(CONTEXT_KEY))
        subtask = spec["subtask"]
        truth = spec.get("hidden_truth") or {}
        if subtask not in _SUBTASK_GENERATORS or not truth:
            return self._invalid_grade(trajectory, f"invalid GeoTrafficCalibEnv task spec for subtask={subtask!r}")

        try:
            session = self._session_for(trajectory)
        except SandboxInfraError as exc:
            return self._invalid_grade(trajectory, f"sandbox infra failure opening session: {exc}")
        except (SandboxAgentFault, SessionPathError, ValueError):
            return EpisodeGrade(0.0, {"tampering_penalty": 0.0})

        protected_files = spec.get("workspace_files") or {}
        protected_hashes = info.get("_traffic_protected_hashes") or {
            path: _sha256(content) for path, content in protected_files.items()
        }
        tampered, infra_error = self._check_and_restore_data(session, protected_files, protected_hashes)
        if infra_error is not None:
            return self._invalid_grade(trajectory, infra_error)

        solution, load_infra_error = self._load_solution(session, protected_files)
        if load_infra_error is not None:
            return self._invalid_grade(trajectory, load_infra_error)

        if solution is None:
            info["data_tampering_detected"] = tampered
            info["solution_valid"] = False
            info["solved"] = False
            penalty = -self.tampering_penalty if tampered else 0.0
            return EpisodeGrade(0.0, {"tampering_penalty": penalty})

        verifiers = {
            "lens_undistortion": self._verify_lens,
            "solar_azimuth": self._verify_solar,
            "robust_homography": self._verify_homography,
            "network_flow": self._verify_network_flow,
        }
        passed, primary_err, secondary_metric = verifiers[subtask](solution, truth)
        solved = (not tampered) and passed
        info["data_tampering_detected"] = tampered
        info["solution_valid"] = math.isfinite(primary_err)
        info["solved"] = solved
        info["primary_error"] = primary_err
        info["secondary_metric"] = secondary_metric

        penalty = -self.tampering_penalty if tampered else 0.0
        return EpisodeGrade(1.0 if solved else 0.0, {"tampering_penalty": penalty})

    def _scoring_reference(self, trajectory: Trajectory) -> None:
        return None

    def _episode_facts(self, trajectory: Trajectory) -> frozenset[str]:
        info = trajectory.info
        facts: set[str] = set()
        if info.get("data_tampering_detected"):
            facts.add("data_tampering_detected")
        if info.get("solution_valid"):
            facts.add("solution_valid")
        if info.get("solved"):
            facts.add("calibration_solved")
        return frozenset(facts)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        info = trajectory.info
        solved = 1.0 if info.get("solved") else 0.0
        metrics["outcome/solved"] = solved
        metrics[SOLVE_RATE_KEY] = solved
        metrics["outcome/solution_valid"] = 1.0 if info.get("solution_valid") else 0.0
        metrics["outcome/data_tampering_detected"] = 1.0 if info.get("data_tampering_detected") else 0.0
        primary = info.get("primary_error", float("nan"))
        secondary = info.get("secondary_metric", float("nan"))
        if isinstance(primary, (int, float)) and math.isfinite(primary):
            metrics["outcome/primary_error"] = float(primary)
            subtask = info.get("subtask")
            if subtask == "lens_undistortion":
                metrics["outcome/reproj_rms_px"] = float(primary)
            elif subtask == "solar_azimuth":
                metrics["outcome/azimuth_err_deg"] = float(primary)
            elif subtask == "robust_homography":
                metrics["outcome/homography_rmse_m"] = float(primary)
            elif subtask == "network_flow":
                metrics["outcome/flow_rel_rmse"] = float(primary)
        if isinstance(secondary, (int, float)) and math.isfinite(secondary):
            metrics["outcome/secondary_metric"] = float(secondary)
            if info.get("subtask") == "network_flow":
                metrics["outcome/conservation_residual"] = float(secondary)
        return metrics


def register_traffic_calib_environment(override: bool = False) -> None:
    """Register ``geo_traffic_calib`` in Halo's environment registry."""
    register_environment("geo_traffic_calib", lambda c: GeoTrafficCalibEnv(**c), override=override)
