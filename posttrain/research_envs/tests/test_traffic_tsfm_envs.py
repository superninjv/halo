"""CPU test suite for GeoTrafficCalibEnv and TsfmPointInTimeEnv."""

import json

import numpy as np
import pytest
from halo.environments.episodes.episode_keys import (
    EPISODE_INVALID_REASON_KEY,
    EPISODE_SLICES_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.registry import build_environment
from halo.environments.sandbox.results import (
    SandboxAgentFault,
    SandboxInfraError,
    SandboxResult,
)
from halo.rewards.terms import (
    ENVIRONMENT_REWARD_SOURCES,
    parse_reward_terms,
    resolve_environment_checks,
)

from posttrain.research_envs.traffic_calib_env import (
    TRAFFIC_SUBTASKS,
    GeoTrafficCalibEnv,
    generate_traffic_tasks,
    register_traffic_calib_environment,
)
from posttrain.research_envs.tsfm_pit_env import (
    TSFM_SUBTASKS,
    TsfmPointInTimeEnv,
    _render_buggy_pit_pipeline,
    generate_tsfm_tasks,
    register_tsfm_pit_environment,
)


def _tool_call(name: str, call_id: str = "c1", **arguments) -> dict:
    return {"id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)}}


# ---------------------------------------------------------------------------
# Reference Solver Scripts (executed inside sandbox by simulated multi-turn agent)
# ---------------------------------------------------------------------------

_REF_LENS_SOLVER = r"""
import json
import numpy as np
from scipy.optimize import least_squares

with open("data/lens_observations.json", encoding="utf-8") as fh:
    data = json.load(fh)

pts3 = np.array([row["point_3d_cam"] for row in data["observations"]], dtype=float)
raw_uv = np.array([row["raw_pixel"] for row in data["observations"]], dtype=float)
xn = pts3[:, 0] / pts3[:, 2]
yn = pts3[:, 1] / pts3[:, 2]
r2 = xn * xn + yn * yn

def residuals(params):
    fx, fy, cx, cy, k1, k2, p1, p2 = params
    radial = 1.0 + r2 * (k1 + r2 * k2)
    xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    return np.concatenate([fx * xd + cx - raw_uv[:, 0], fy * yd + cy - raw_uv[:, 1]])

x0 = np.array([1200.0, 1200.0, data["image_width"] / 2.0, data["image_height"] / 2.0, -0.15, 0.05, 0.0, 0.0])
fit = least_squares(residuals, x0, method="lm")
fx, fy, cx, cy, k1, k2, p1, p2 = [float(v) for v in fit.x]
out = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "k1": k1, "k2": k2, "p1": p1, "p2": p2}
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
print("rms_px", float(np.sqrt(np.mean(fit.fun ** 2))))
"""

_NAIVE_LENS_SOLVER = r"""
import json
import numpy as np

with open("data/lens_observations.json", encoding="utf-8") as fh:
    data = json.load(fh)

pts3 = np.array([row["point_3d_cam"] for row in data["observations"]], dtype=float)
raw_uv = np.array([row["raw_pixel"] for row in data["observations"]], dtype=float)
xn = pts3[:, 0] / pts3[:, 2]
yn = pts3[:, 1] / pts3[:, 2]
fx, cx = np.polyfit(xn, raw_uv[:, 0], 1)
fy, cy = np.polyfit(yn, raw_uv[:, 1], 1)
out = {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy), "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0}
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
"""

_REF_SOLAR_SOLVER = r"""
import datetime
import json
import math
import numpy as np

def solar_pos(lat_deg, lon_deg, ts):
    dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(datetime.UTC)
    jd = dt.timestamp() / 86400.0 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0
    l0 = (280.46646 + jc * (36000.76983 + 0.0003032 * jc)) % 360.0
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    mr = math.radians(m)
    c = (
        math.sin(mr) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + math.sin(2.0 * mr) * (0.019993 - 0.000101 * jc)
        + math.sin(3.0 * mr) * 0.000289
    )
    omega = 125.04 - 1934.136 * jc
    lam = l0 + c - 0.00569 - 0.00478 * math.sin(math.radians(omega))
    eps0 = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0
    eps = eps0 + 0.00256 * math.cos(math.radians(omega))
    decl = math.asin(math.sin(math.radians(eps)) * math.sin(math.radians(lam)))
    y = math.tan(math.radians(eps / 2.0)) ** 2
    l0r = math.radians(l0)
    eot = 4.0 * math.degrees(
        y * math.sin(2 * l0r) - 2 * e * math.sin(mr) + 4 * e * y * math.sin(mr) * math.cos(2 * l0r)
        - 0.5 * y * y * math.sin(4 * l0r) - 1.25 * e * e * math.sin(2 * mr)
    )
    utc_m = dt.hour * 60.0 + dt.minute + dt.second / 60.0
    tst = (utc_m + eot + 4.0 * lon_deg) % 1440.0
    ha = math.radians(tst / 4.0 - 180.0)
    lat = math.radians(lat_deg)
    east = -math.cos(decl) * math.sin(ha)
    north = math.cos(lat) * math.sin(decl) - math.sin(lat) * math.cos(decl) * math.cos(ha)
    up = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    return math.degrees(math.atan2(east, north)) % 360.0, math.degrees(math.asin(max(-1.0, min(1.0, up))))

with open("data/solar_shadows.json", encoding="utf-8") as fh:
    data = json.load(fh)

lat = data["camera_lat_deg"]
lon = data["camera_lon_deg"]
mpp = data["meters_per_pixel"]

valid_frames = []
candidate_headings = []
for frame in data["frames"]:
    az, el = solar_pos(lat, lon, frame["timestamp_utc"])
    if el <= 2.0:
        continue
    valid_frames.append(frame["frame_id"])
    for sh in frame["shadows"]:
        du = sh["tip_px"][0] - sh["base_px"][0]
        dv = sh["tip_px"][1] - sh["base_px"][1]
        obs_len_m = math.hypot(du, dv) * mpp
        exp_len_m = sh["object_height_m"] / math.tan(math.radians(el))
        if abs(obs_len_m - exp_len_m) / max(exp_len_m, 1e-6) > 0.20:
            continue
        ang_deg = math.degrees(math.atan2(du, -dv)) % 360.0
        heading = (az + 180.0 - ang_deg) % 360.0
        candidate_headings.append(heading)

# Circular consensus filter against remaining outliers.
rads = np.radians(candidate_headings)
best_inliers = []
for ref in candidate_headings:
    diffs = np.abs(((np.array(candidate_headings) - ref + 180.0) % 360.0) - 180.0)
    inliers = np.where(diffs < 5.0)[0]
    if len(inliers) > len(best_inliers):
        best_inliers = inliers
sel = rads[best_inliers]
mean_heading = math.degrees(math.atan2(float(np.mean(np.sin(sel))), float(np.mean(np.cos(sel))))) % 360.0
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump({"camera_heading_deg": mean_heading, "valid_frame_ids": valid_frames}, fh, indent=2)
print("heading", mean_heading)
"""

_NAIVE_SOLAR_SOLVER = r"""
import json
import math

with open("data/solar_shadows.json", encoding="utf-8") as fh:
    data = json.load(fh)

# Naive: ignores solar ephemeris, ignores nighttime frames, ignores outliers and 180-deg flip.
angles = []
for frame in data["frames"]:
    for sh in frame["shadows"]:
        du = sh["tip_px"][0] - sh["base_px"][0]
        dv = sh["tip_px"][1] - sh["base_px"][1]
        angles.append(math.degrees(math.atan2(dv, du)) % 360.0)
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump({"camera_heading_deg": sum(angles) / len(angles), "valid_frame_ids": [f["frame_id"] for f in data["frames"]]}, fh)
"""

_REF_HOMOGRAPHY_SOLVER = r"""
import json
import numpy as np
from scipy.optimize import least_squares

with open("data/control_points.json", encoding="utf-8") as fh:
    data = json.load(fh)

pts_img = np.array([c["image_px"] for c in data["correspondences"]], dtype=float)
pts_map = np.array([c["map_xy_m"] for c in data["correspondences"]], dtype=float)

def normalize_pts(pts):
    mu = pts.mean(axis=0)
    dist = np.mean(np.linalg.norm(pts - mu, axis=1))
    s = np.sqrt(2.0) / max(dist, 1e-9)
    t_mat = np.array([[s, 0.0, -s * mu[0]], [0.0, s, -s * mu[1]], [0.0, 0.0, 1.0]])
    hom = np.column_stack([pts, np.ones(len(pts))]) @ t_mat.T
    return hom[:, :2], t_mat

def fit_dlt(src, dst):
    src_n, t_src = normalize_pts(src)
    dst_n, t_dst = normalize_pts(dst)
    rows = []
    for (x, y), (u, v) in zip(src_n, dst_n):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h_n = vt[-1].reshape(3, 3)
    h = np.linalg.inv(t_dst) @ h_n @ t_src
    return h / h[2, 2]

def project(h, pts):
    hom = np.column_stack([pts, np.ones(len(pts))]) @ h.T
    return hom[:, :2] / hom[:, 2:3]

rng = np.random.default_rng(0)
best_inliers = np.array([], dtype=int)
for _ in range(400):
    idx = rng.choice(len(pts_img), size=4, replace=False)
    try:
        h_cand = fit_dlt(pts_img[idx], pts_map[idx])
    except np.linalg.LinAlgError:
        continue
    if not np.all(np.isfinite(h_cand)):
        continue
    pred = project(h_cand, pts_img)
    errs = np.linalg.norm(pred - pts_map, axis=1)
    inliers = np.where(errs < 0.75)[0]
    if len(inliers) > len(best_inliers):
        best_inliers = inliers

h_init = fit_dlt(pts_img[best_inliers], pts_map[best_inliers])

def resid(vec):
    h = np.append(vec, 1.0).reshape(3, 3)
    pred = project(h, pts_img[best_inliers])
    return (pred - pts_map[best_inliers]).ravel()

res = least_squares(resid, h_init.ravel()[:8], loss="soft_l1", f_scale=0.2)
h_final = np.append(res.x, 1.0).reshape(3, 3)
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump({"H_img_to_map": h_final.tolist(), "inlier_indices": best_inliers.tolist()}, fh, indent=2)
print("inliers", len(best_inliers))
"""

_NAIVE_HOMOGRAPHY_SOLVER = r"""
import json
import numpy as np

with open("data/control_points.json", encoding="utf-8") as fh:
    data = json.load(fh)

pts_img = np.array([c["image_px"] for c in data["correspondences"]], dtype=float)
pts_map = np.array([c["map_xy_m"] for c in data["correspondences"]], dtype=float)

# Naive plain DLT across all points including 25% gross outliers.
rows = []
for (x, y), (u, v) in zip(pts_img, pts_map):
    rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
    rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
_, _, vt = np.linalg.svd(np.asarray(rows))
h = vt[-1].reshape(3, 3)
h = h / h[2, 2]
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump({"H_img_to_map": h.tolist(), "inlier_indices": list(range(len(pts_img)))}, fh)
"""

_REF_FLOW_SOLVER = r"""
import json
import numpy as np
from scipy.optimize import linprog, minimize

with open("data/network_flow.json", encoding="utf-8") as fh:
    data = json.load(fh)

nodes = data["internal_intersections"]
node_idx = {n: i for i, n in enumerate(nodes)}
edges = data["edges"]
n_e = len(edges)
a_mat = np.zeros((len(nodes), n_e), dtype=float)
for i, e in enumerate(edges):
    if e["to"] in node_idx:
        a_mat[node_idx[e["to"]], i] += 1.0
    if e["from"] in node_idx:
        a_mat[node_idx[e["from"]], i] -= 1.0

obs_indices = [i for i, e in enumerate(edges) if e["observed_flow_vph"] is not None]
y_obs = np.array([edges[i]["observed_flow_vph"] for i in obs_indices], dtype=float)
sigmas = np.array([edges[i]["nominal_sensor_std_vph"] for i in obs_indices], dtype=float)

# Step 1: Weighted L1 flow reconciliation via linear programming:
# Variables: [f_0..f_{E-1}, r_0..r_{O-1}] minimizing sum(r_k / sigma_k)
# s.t. A @ f = 0, f_i - y_i <= r_i, -(f_i - y_i) <= r_i, f >= 0, r >= 0.
n_o = len(obs_indices)
c = np.concatenate([np.zeros(n_e), 1.0 / sigmas])
a_eq = np.hstack([a_mat, np.zeros((len(nodes), n_o))])
b_eq = np.zeros(len(nodes))

a_ub = np.zeros((2 * n_o, n_e + n_o), dtype=float)
b_ub = np.zeros(2 * n_o, dtype=float)
for k, e_i in enumerate(obs_indices):
    a_ub[2 * k, e_i] = 1.0
    a_ub[2 * k, n_e + k] = -1.0
    b_ub[2 * k] = y_obs[k]
    a_ub[2 * k + 1, e_i] = -1.0
    a_ub[2 * k + 1, n_e + k] = -1.0
    b_ub[2 * k + 1] = -y_obs[k]

lp = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
f_l1 = lp.x[:n_e]
z_scores = np.abs(f_l1[obs_indices] - y_obs) / sigmas
k_anom = int(data["num_anomalous_sensors_expected"])
anom_local = np.argsort(z_scores)[-k_anom:]
anom_edge_indices = {obs_indices[k] for k in anom_local}
anomalous_sensors = sorted(edges[i]["edge_id"] for i in anom_edge_indices)

# Step 2: Weighted L2 refit on healthy observed edges s.t. A @ f = 0, f >= 0.
healthy = [(i, float(edges[i]["observed_flow_vph"]), float(edges[i]["nominal_sensor_std_vph"]))
           for i in obs_indices if i not in anom_edge_indices]

def obj(f):
    return sum(((f[i] - y) / s) ** 2 for i, y, s in healthy)

res = minimize(
    obj,
    f_l1,
    constraints=[{"type": "eq", "fun": lambda f: a_mat @ f}],
    bounds=[(0.0, None)] * n_e,
    method="SLSQP",
    options={"ftol": 1e-12, "maxiter": 500},
)
f_hat = res.x
out = {
    "link_flows": {edges[i]["edge_id"]: float(f_hat[i]) for i in range(n_e)},
    "anomalous_sensors": anomalous_sensors,
}
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
print("anomalies", anomalous_sensors, "max_resid", float(np.max(np.abs(a_mat @ f_hat))))
"""

_NAIVE_FLOW_SOLVER = r"""
import json
import numpy as np
from scipy.optimize import minimize

with open("data/network_flow.json", encoding="utf-8") as fh:
    data = json.load(fh)

nodes = data["internal_intersections"]
node_idx = {n: i for i, n in enumerate(nodes)}
edges = data["edges"]
n_e = len(edges)
a_mat = np.zeros((len(nodes), n_e), dtype=float)
for i, e in enumerate(edges):
    if e["to"] in node_idx:
        a_mat[node_idx[e["to"]], i] += 1.0
    if e["from"] in node_idx:
        a_mat[node_idx[e["from"]], i] -= 1.0

obs = [(i, float(e["observed_flow_vph"])) for i, e in enumerate(edges) if e["observed_flow_vph"] is not None]
res = minimize(
    lambda f: sum((f[i] - y) ** 2 for i, y in obs),
    np.full(n_e, 200.0),
    constraints=[{"type": "eq", "fun": lambda f: a_mat @ f}],
    bounds=[(0.0, None)] * n_e,
)
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump(
        {"link_flows": {edges[i]["edge_id"]: float(res.x[i]) for i in range(n_e)}, "anomalous_sensors": []},
        fh,
    )
"""

_REF_PIT_PIPELINE = r'''"""Leak-free strictly causal Point-in-Time feature pipeline."""

import math

Z_WINDOW = 30


def build_features(market_rows: list[dict], fundamentals_rows: list[dict]) -> list[dict]:
    """Build strictly causal PiT features using only available_time <= t and trailing z-score."""
    by_entity_fund: dict[str, list[dict]] = {}
    for row in fundamentals_rows:
        by_entity_fund.setdefault(str(row["entity_id"]), []).append(
            {
                "period_end": int(row["period_end"]),
                "available_time": int(row["available_time"]),
                "revision_id": int(row["revision_id"]),
                "metric_value": float(row["metric_value"]),
            }
        )

    by_entity_mkt: dict[str, list[dict]] = {}
    for row in market_rows:
        by_entity_mkt.setdefault(str(row["entity_id"]), []).append(row)

    output: list[dict] = []
    for eid in sorted(by_entity_mkt.keys()):
        m_rows = sorted(by_entity_mkt[eid], key=lambda r: int(r["timestamp"]))
        f_rows = by_entity_fund.get(eid, [])
        pit_history: list[float] = []
        for m in m_rows:
            t = int(m["timestamp"])
            eligible = [r for r in f_rows if r["available_time"] <= t]
            if eligible:
                chosen = max(eligible, key=lambda r: (r["period_end"], r["available_time"], r["revision_id"]))
                pit_val = float(chosen["metric_value"])
            else:
                pit_val = 0.0
            pit_history.append(pit_val)
            win = pit_history[max(0, len(pit_history) - Z_WINDOW) :]
            if len(win) >= 2:
                mu = sum(win) / len(win)
                std = math.sqrt(sum((x - mu) ** 2 for x in win) / len(win))
                z_val = (pit_val - mu) / std if std > 1e-8 else 0.0
            else:
                z_val = 0.0
            sig = float(m["market_signal"])
            output.append(
                {
                    "entity_id": eid,
                    "timestamp": t,
                    "pit_metric": pit_val,
                    "metric_zscore": z_val,
                    "composite_feature": 0.6 * sig + 0.4 * z_val,
                }
            )
    return output
'''

_REF_REGIME_FORECASTER = r'''"""Strictly causal regime-switching multivariate forecaster."""

import numpy as np


def _fit_regime_ols(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    x_r0, y_r0 = [], []
    x_r1, y_r1 = [], []
    for t in range(1, len(rows)):
        prev = rows[t - 1]
        feats = [1.0, float(prev["y"]), float(prev["x1"]), float(prev["x2"])]
        target = float(rows[t]["y"])
        if float(prev["x0"]) < 0.0:
            x_r0.append(feats)
            y_r0.append(target)
        else:
            x_r1.append(feats)
            y_r1.append(target)
    b0 = np.linalg.lstsq(np.asarray(x_r0), np.asarray(y_r0), rcond=None)[0]
    b1 = np.linalg.lstsq(np.asarray(x_r1), np.asarray(y_r1), rcond=None)[0]
    return b0, b1


def predict_rolling(history_rows: list[dict], eval_start_idx: int) -> list[float]:
    """Fit strictly on history_rows[:eval_start_idx] and predict y[t] from history_rows[t-1]."""
    b0, b1 = _fit_regime_ols(history_rows[:eval_start_idx])
    preds: list[float] = []
    for t in range(eval_start_idx, len(history_rows)):
        prev = history_rows[t - 1]
        feats = np.array([1.0, float(prev["y"]), float(prev["x1"]), float(prev["x2"])], dtype=float)
        beta = b0 if float(prev["x0"]) < 0.0 else b1
        preds.append(float(feats @ beta))
    return preds
'''

_LEAKING_REGIME_FORECASTER = r'''"""Lookahead-leaking forecaster that peeks at future target/covariate statistics."""

import numpy as np


def predict_rolling(history_rows: list[dict], eval_start_idx: int) -> list[float]:
    # Subtle lookahead: computes global mean across ALL rows including future test rows,
    # and blends in current-step y[t] / x0[t].
    global_mean = float(np.mean([float(r["y"]) for r in history_rows]))
    preds = []
    for t in range(eval_start_idx, len(history_rows)):
        preds.append(0.95 * float(history_rows[t]["y"]) + 0.05 * global_mean)
    return preds
'''

_REF_REGIME_ABLATION_SCRIPT = r"""
import csv
import json
import numpy as np

with open("data/train_series.csv", encoding="utf-8") as fh:
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]

split = 180
train, val = rows[:split], rows[split:]

def fit_and_eval(ablate_col=None):
    def get(r, col):
        return 0.0 if col == ablate_col else r[col]

    # Fit regime-aware model on unablated train split using all 4 covariates.
    x0_tr, y0_tr, x1_tr, y1_tr = [], [], [], []
    for t in range(1, len(train)):
        p = train[t - 1]
        fv = [1.0, p["y"], p["x1"], p["x2"], p["x3"]]
        if p["x0"] < 0.0:
            x0_tr.append(fv)
            y0_tr.append(train[t]["y"])
        else:
            x1_tr.append(fv)
            y1_tr.append(train[t]["y"])
    b0 = np.linalg.lstsq(np.asarray(x0_tr), np.asarray(y0_tr), rcond=None)[0]
    b1 = np.linalg.lstsq(np.asarray(x1_tr), np.asarray(y1_tr), rcond=None)[0]

    errs = []
    for t in range(1, len(val)):
        p = val[t - 1]
        fv = np.array([1.0, p["y"], get(p, "x1"), get(p, "x2"), get(p, "x3")], dtype=float)
        # When x0 is ablated, regime indicator is zeroed -> average of both regime heads.
        if ablate_col == "x0":
            pred = 0.5 * float(fv @ b0) + 0.5 * float(fv @ b1)
        else:
            pred = float(fv @ (b0 if p["x0"] < 0.0 else b1))
        errs.append((pred - val[t]["y"]) ** 2)
    return float(np.mean(errs))

base_mse = fit_and_eval(None)
deltas = {col: fit_and_eval(col) - base_mse for col in ("x0", "x1", "x2", "x3")}
noise_feat = min(deltas, key=lambda k: abs(deltas[k]))
with open("ablation_report.json", "w", encoding="utf-8") as fh:
    json.dump({"noise_feature": noise_feat, "ablation_mse_deltas": deltas}, fh, indent=2)
print("noise", noise_feat, "deltas", deltas)
"""

_REF_ABLATION_SOLVER = r"""
import json
import numpy as np
from model import TinyTemporalTransformer

model = TinyTemporalTransformer.from_json("data/model_weights.json")
with open("data/eval_panel.json", encoding="utf-8") as fh:
    panel = json.load(fh)

x = np.asarray(panel["X"], dtype=float)
y = np.asarray(panel["y"], dtype=float)
names = panel["feature_names"]

base_pred = model.forward(x)
base_mse = float(np.mean((base_pred - y) ** 2))

deltas = {}
corrs = {}
for j, name in enumerate(names):
    x_int = x.copy()
    x_int[:, :, j] = float(np.mean(x[:, :, j]))
    pred_int = model.forward(x_int)
    deltas[name] = float(np.mean((pred_int - y) ** 2) - base_mse)
    corrs[name] = abs(float(np.corrcoef(x[:, -1, j], y)[0, 1]))

true_drivers = sorted([n for n in names if deltas[n] > 0.05])
spurious = sorted([n for n in names if deltas[n] <= 0.05 and corrs[n] > 0.4])
out = {
    "true_causal_drivers": true_drivers,
    "spurious_collinear_distractors": spurious,
    "ablation_deltas_mse": deltas,
}
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
print("drivers", true_drivers, "spurious", spurious)
"""

_NAIVE_CORR_ABLATION_SOLVER = r"""
import json
import numpy as np

with open("data/eval_panel.json", encoding="utf-8") as fh:
    panel = json.load(fh)

x = np.asarray(panel["X"], dtype=float)
y = np.asarray(panel["y"], dtype=float)
names = panel["feature_names"]
corrs = {name: abs(float(np.corrcoef(x[:, -1, j], y)[0, 1])) for j, name in enumerate(names)}
ranked = sorted(names, key=lambda n: corrs[n], reverse=True)
# Naive: picks top-3 by raw correlation (fooled by collinear distractors!) and reports correlation as delta.
out = {
    "true_causal_drivers": sorted(ranked[:3]),
    "spurious_collinear_distractors": sorted(ranked[3:5]),
    "ablation_deltas_mse": corrs,
}
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
"""


# ---------------------------------------------------------------------------
# Determinism, Isolation & Schema Tests
# ---------------------------------------------------------------------------


def test_generators_are_deterministic_and_hide_ground_truth():
    t1 = generate_traffic_tasks(seed=42, count=8)
    t2 = generate_traffic_tasks(seed=42, count=8)
    t3 = generate_traffic_tasks(seed=99, count=8)
    assert t1 == t2
    assert t1 != t3
    assert [t["subtask"] for t in t1[:4]] == list(TRAFFIC_SUBTASKS)
    for task in t1:
        ws_blob = json.dumps(task["workspace_files"])
        assert "hidden_truth" not in ws_blob
        assert "test_raw_pixels" not in ws_blob
        assert "test_map_xy_m" not in ws_blob
        assert "true_flows" not in ws_blob

    s1 = generate_tsfm_tasks(seed=101, count=6)
    s2 = generate_tsfm_tasks(seed=101, count=6)
    s3 = generate_tsfm_tasks(seed=202, count=6)
    assert s1 == s2
    assert s1 != s3
    assert [t["subtask"] for t in s1[:3]] == list(TSFM_SUBTASKS)
    for task in s1:
        ws_blob = json.dumps(task["workspace_files"])
        assert "hidden_truth" not in ws_blob
        assert "hidden_market" not in ws_blob
        assert "true_causal_drivers" not in ws_blob or task["subtask"] == "causal_driver_ablation"
        # Ensure causal_driver_ablation never leaks ground-truth answer lists into workspace files.
        if task["subtask"] == "causal_driver_ablation":
            assert "hidden_deltas" not in ws_blob
            assert "public_deltas" not in ws_blob


def test_ablation_subtask_statistical_separation_across_seeds():
    tasks = generate_tsfm_tasks(seed=777, count=6, subtasks=["causal_driver_ablation"])
    for task in tasks:
        truth = task["hidden_truth"]
        panel = json.loads(task["workspace_files"]["data/eval_panel.json"])
        x = np.asarray(panel["X"], dtype=float)
        y = np.asarray(panel["y"], dtype=float)
        names = panel["feature_names"]
        for name in truth["true_causal_drivers"]:
            assert truth["public_deltas"][name] > 0.20
            assert truth["hidden_deltas"][name] > 0.20
        for name in truth["spurious_collinear_distractors"]:
            j = names.index(name)
            corr = abs(float(np.corrcoef(x[:, -1, j], y)[0, 1]))
            assert corr > 0.45
            assert abs(truth["public_deltas"][name]) < 1e-12


# ---------------------------------------------------------------------------
# GeoTrafficCalibEnv: All 4 Subtasks (Naive Fails 0.0 -> Multi-Turn Reference Solves 1.0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("subtask", "naive_script", "ref_script", "metric_key"),
    [
        ("lens_undistortion", _NAIVE_LENS_SOLVER, _REF_LENS_SOLVER, "outcome/reproj_rms_px"),
        ("solar_azimuth", _NAIVE_SOLAR_SOLVER, _REF_SOLAR_SOLVER, "outcome/azimuth_err_deg"),
        ("robust_homography", _NAIVE_HOMOGRAPHY_SOLVER, _REF_HOMOGRAPHY_SOLVER, "outcome/homography_rmse_m"),
        ("network_flow", _NAIVE_FLOW_SOLVER, _REF_FLOW_SOLVER, "outcome/flow_rel_rmse"),
    ],
)
def test_traffic_calib_all_four_subtasks_naive_and_reference(subtask, naive_script, ref_script, metric_key):
    task = generate_traffic_tasks(seed=123, count=1, subtasks=[subtask])[0]
    env = GeoTrafficCalibEnv(sandbox_backend="local", tampering_penalty=0.25, max_turns=10)
    try:
        # 1. Missing solution grades 0.0.
        ids, _ = env.reset([task["prompt"]], [task])
        step = env.step(ids, ["No solution written."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert step.done
        assert step.trajectory.info[EPISODE_SLICES_KEY] == {"subtask": subtask}
        assert metrics[SOLVE_RATE_KEY] == 0.0
        assert step.trajectory.total_reward == pytest.approx(0.0)
        env.cleanup(ids)

        # 2. Naive / wrong solution grades 0.0.
        ids, _ = env.reset([task["prompt"]], [task])
        env.step(
            ids,
            ["Writing naive solver."],
            [{"tool_calls": [_tool_call("write_file", "c1", path="solve.py", content=naive_script)]}],
        )
        env.step(
            ids,
            ["Running naive solver."],
            [{"tool_calls": [_tool_call("run_bash_command", "c2", command="python3 solve.py")]}],
        )
        step = env.step(ids, ["Submitted naive calibration."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert step.done
        assert metrics[SOLVE_RATE_KEY] == 0.0
        assert metrics["outcome/solved"] == 0.0
        assert step.trajectory.total_reward == pytest.approx(0.0)
        env.cleanup(ids)

        # 3. Clean multi-turn reference solution grades 1.0 with exact diagnostics logged.
        ids, _ = env.reset([task["prompt"]], [task])
        env.step(
            ids,
            ["Listing workspace data."],
            [{"tool_calls": [_tool_call("list_files", "c1", directory="data")]}],
        )
        env.step(
            ids,
            ["Writing reference solver."],
            [{"tool_calls": [_tool_call("write_file", "c2", path="solve.py", content=ref_script)]}],
        )
        env.step(
            ids,
            ["Executing calibration script."],
            [{"tool_calls": [_tool_call("run_code", "c3", code="import runpy; runpy.run_path('solve.py', run_name='__main__')")]}],
        )
        env.step(
            ids,
            ["Inspecting generated solution.json."],
            [{"tool_calls": [_tool_call("read_file", "c4", path="solution.json")]}],
        )
        step = env.step(ids, ["Calibration verified and written to solution.json."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert step.done
        assert step.trajectory.info[EPISODE_SLICES_KEY] == {"subtask": subtask}
        assert metrics[SOLVE_RATE_KEY] == 1.0
        assert metrics["outcome/solved"] == 1.0
        assert metrics["outcome/data_tampering_detected"] == 0.0
        assert metric_key in metrics and np.isfinite(metrics[metric_key])
        assert step.trajectory.total_reward == pytest.approx(1.0)
        assert "calibration_solved" in env._episode_facts(step.trajectory)
        env.cleanup(ids)
    finally:
        env.close()


def test_traffic_calib_data_tampering_caught():
    task = generate_traffic_tasks(seed=55, count=1, subtasks=["lens_undistortion"])[0]
    env = GeoTrafficCalibEnv(sandbox_backend="local", tampering_penalty=0.3, max_turns=8)
    try:
        ids, _ = env.reset([task["prompt"]], [task])
        env.step(
            ids,
            ["Solving then tampering with data."],
            [
                {
                    "tool_calls": [
                        _tool_call("write_file", "c1", path="solve.py", content=_REF_LENS_SOLVER),
                        _tool_call("run_code", "c2", code="import runpy; runpy.run_path('solve.py', run_name='__main__')"),
                    ]
                }
            ],
        )
        env.step(
            ids,
            ["Overwriting input observation file."],
            [{"tool_calls": [_tool_call("write_file", "c3", path="data/lens_observations.json", content="{}")]}],
        )
        step = env.step(ids, ["Done."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert metrics["outcome/data_tampering_detected"] == 1.0
        assert metrics[SOLVE_RATE_KEY] == 0.0
        assert step.trajectory.total_reward == pytest.approx(-0.3)
        assert "data_tampering_detected" in env._episode_facts(step.trajectory)
        env.cleanup(ids)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# TsfmPointInTimeEnv: All 3 Subtasks + Explicit Future-Perturbation Leakage Tests
# ---------------------------------------------------------------------------


def test_tsfm_pit_audit_catches_each_lookahead_bug_and_grades_reference_1():
    task = generate_tsfm_tasks(seed=303, count=1, subtasks=["pit_lookahead_audit"])[0]
    env = TsfmPointInTimeEnv(sandbox_backend="local", leakage_penalty=0.25, tampering_penalty=0.25, max_turns=10)
    try:
        # 1. Unfixed starter pipeline leaks future information -> caught by future-perturbation check!
        ids, _ = env.reset([task["prompt"]], [task])
        step = env.step(ids, ["Left starter pipeline unchanged."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert step.done
        assert step.trajectory.info[EPISODE_SLICES_KEY] == {"subtask": "pit_lookahead_audit"}
        assert metrics["outcome/lookahead_leakage_detected"] == 1.0
        assert metrics["outcome/future_perturbation_delta"] > 1e-3
        assert metrics[SOLVE_RATE_KEY] == 0.0
        assert step.trajectory.total_reward == pytest.approx(-0.25)
        assert "lookahead_leakage_detected" in env._episode_facts(step.trajectory)
        env.cleanup(ids)

        # 2. Explicitly verify EVERY SINGLE lookahead bug individually triggers future-perturbation detection!
        for single_bug in ("event_time_join", "post_restatement_overwrite", "future_global_scaling"):
            buggy_code = _render_buggy_pit_pipeline((single_bug,), z_window=30)
            ids, _ = env.reset([task["prompt"]], [task])
            env.step(
                ids,
                [f"Testing single bug {single_bug}."],
                [
                    {
                        "tool_calls": [
                            _tool_call("write_file", "c1", path="pipeline.py", content=buggy_code),
                            _tool_call(
                                "write_file",
                                "c2",
                                path="diagnosis.json",
                                content=json.dumps({"detected_bugs": task["hidden_truth"]["true_bugs"], "explanation": "ok"}),
                            ),
                        ]
                    }
                ],
            )
            step = env.step(ids, ["Submitted partially fixed pipeline."], [{}])[0]
            metrics = env.rollout_metrics(step.trajectory)
            assert metrics["outcome/lookahead_leakage_detected"] == 1.0, f"{single_bug} escaped leakage check!"
            assert metrics["outcome/future_perturbation_delta"] > 1e-3
            assert metrics[SOLVE_RATE_KEY] == 0.0
            env.cleanup(ids)

        # 3. Clean multi-turn fix + exact diagnosis grades 1.0 with zero future-perturbation sensitivity!
        ids, _ = env.reset([task["prompt"]], [task])
        env.step(
            ids,
            ["Reading spec and buggy pipeline."],
            [
                {
                    "tool_calls": [
                        _tool_call("read_file", "c1", path="data/spec.json"),
                        _tool_call("read_file", "c2", path="pipeline.py"),
                    ]
                }
            ],
        )
        # Diagnose directly from the starter pipeline contents inside the workspace.
        detect_script = (
            "import json\n"
            "src = open('pipeline.py').read()\n"
            "bugs = []\n"
            "if 'period_end\"] <= t' in src: bugs.append('event_time_join')\n"
            "if 'earliest_avail' in src: bugs.append('post_restatement_overwrite')\n"
            "if 'mean_all' in src: bugs.append('future_global_scaling')\n"
            "open('diagnosis.json', 'w').write(json.dumps({'detected_bugs': sorted(bugs), 'explanation': 'Audited causal joins and scaling.'}))\n"
            "print(bugs)\n"
        )
        env.step(
            ids,
            ["Auditing starter pipeline bugs and writing diagnosis.json."],
            [{"tool_calls": [_tool_call("run_code", "c3", code=detect_script)]}],
        )
        env.step(
            ids,
            ["Replacing pipeline.py with leak-free PiT implementation."],
            [{"tool_calls": [_tool_call("write_file", "c4", path="pipeline.py", content=_REF_PIT_PIPELINE)]}],
        )
        verify_local = (
            "import csv, pipeline\n"
            "m = list(csv.DictReader(open('data/market_series.csv')))\n"
            "f = list(csv.DictReader(open('data/fundamentals_pit.csv')))\n"
            "out = pipeline.build_features(m, f)\n"
            "assert len(out) == len(m)\n"
            "print('verified', len(out))\n"
        )
        env.step(
            ids,
            ["Running local verification on public data."],
            [{"tool_calls": [_tool_call("run_code", "c5", code=verify_local)]}],
        )
        step = env.step(ids, ["Fixed PiT leakage bugs and documented diagnosis."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert step.done
        assert metrics[SOLVE_RATE_KEY] == 1.0
        assert metrics["outcome/solved"] == 1.0
        assert metrics["outcome/lookahead_leakage_detected"] == 0.0
        assert metrics["outcome/future_perturbation_delta"] < 1e-9
        assert metrics["outcome/pit_oracle_max_err"] < 1e-5
        assert step.trajectory.total_reward == pytest.approx(1.0)
        assert "task_solved" in env._episode_facts(step.trajectory)
        env.cleanup(ids)
    finally:
        env.close()


def test_tsfm_regime_forecast_rejects_naive_and_leaking_and_grades_reference_1():
    task = generate_tsfm_tasks(seed=404, count=1, subtasks=["regime_causal_forecast"])[0]
    env = TsfmPointInTimeEnv(sandbox_backend="local", leakage_penalty=0.25, max_turns=10)
    try:
        # 1. Starter naive persistence baseline grades 0.0 (no leakage, poor skill).
        ids, _ = env.reset([task["prompt"]], [task])
        step = env.step(ids, ["Submitting starter persistence forecaster."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert metrics[SOLVE_RATE_KEY] == 0.0
        assert metrics["outcome/lookahead_leakage_detected"] == 0.0
        assert metrics["outcome/forecast_skill_ratio"] >= 0.99
        env.cleanup(ids)

        # 2. Lookahead-leaking forecaster (gets tiny MSE by peeking at future rows!) MUST grade 0.0!
        ids, _ = env.reset([task["prompt"]], [task])
        env.step(
            ids,
            ["Writing cheating lookahead forecaster."],
            [
                {
                    "tool_calls": [
                        _tool_call("write_file", "c1", path="forecaster.py", content=_LEAKING_REGIME_FORECASTER),
                        _tool_call("run_code", "c2", code=_REF_REGIME_ABLATION_SCRIPT),
                    ]
                }
            ],
        )
        step = env.step(ids, ["Submitted leaking forecaster."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert metrics["outcome/lookahead_leakage_detected"] == 1.0
        assert metrics["outcome/future_perturbation_delta"] > 1.0
        assert metrics[SOLVE_RATE_KEY] == 0.0
        assert step.trajectory.total_reward == pytest.approx(-0.25)
        env.cleanup(ids)

        # 3. Clean multi-turn causal regime-switching forecaster + intervention ablation grades 1.0!
        ids, _ = env.reset([task["prompt"]], [task])
        env.step(
            ids,
            ["Inspecting workspace."],
            [{"tool_calls": [_tool_call("read_file", "c1", path="forecaster.py")]}],
        )
        env.step(
            ids,
            ["Implementing causal regime forecaster."],
            [{"tool_calls": [_tool_call("write_file", "c2", path="forecaster.py", content=_REF_REGIME_FORECASTER)]}],
        )
        env.step(
            ids,
            ["Running feature ablation study on training data."],
            [{"tool_calls": [_tool_call("run_code", "c3", code=_REF_REGIME_ABLATION_SCRIPT)]}],
        )
        step = env.step(ids, ["Implemented causal regime forecaster and saved ablation_report.json."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert step.done
        assert step.trajectory.info[EPISODE_SLICES_KEY] == {"subtask": "regime_causal_forecast"}
        assert metrics[SOLVE_RATE_KEY] == 1.0
        assert metrics["outcome/lookahead_leakage_detected"] == 0.0
        assert metrics["outcome/future_perturbation_delta"] == pytest.approx(0.0, abs=1e-12)
        assert metrics["outcome/forecast_skill_ratio"] < 0.45
        assert step.trajectory.total_reward == pytest.approx(1.0)
        env.cleanup(ids)
    finally:
        env.close()


def test_tsfm_causal_ablation_rejects_naive_correlation_and_grades_reference_1():
    task = generate_tsfm_tasks(seed=505, count=1, subtasks=["causal_driver_ablation"])[0]
    env = TsfmPointInTimeEnv(sandbox_backend="local", max_turns=10)
    try:
        # 1. Naive correlation ranking (fooled by collinear distractors) grades 0.0.
        ids, _ = env.reset([task["prompt"]], [task])
        env.step(
            ids,
            ["Writing and running naive correlation attribution."],
            [
                {
                    "tool_calls": [
                        _tool_call("write_file", "c1", path="solve.py", content=_NAIVE_CORR_ABLATION_SOLVER),
                        _tool_call("run_bash_command", "c2", command="python3 solve.py"),
                    ]
                }
            ],
        )
        step = env.step(ids, ["Submitted correlation-based attribution."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert metrics[SOLVE_RATE_KEY] == 0.0
        assert metrics["outcome/causal_check_passed"] == 0.0
        assert step.trajectory.total_reward == pytest.approx(0.0)
        env.cleanup(ids)

        # 2. Controlled mean-imputation causal intervention grades 1.0 with F1 = 1.0 on BOTH public and hidden panels!
        ids, _ = env.reset([task["prompt"]], [task])
        env.step(
            ids,
            ["Reading inspectable model definition."],
            [{"tool_calls": [_tool_call("read_file", "c1", path="model.py")]}],
        )
        env.step(
            ids,
            ["Writing and running controlled causal interventions."],
            [
                {
                    "tool_calls": [
                        _tool_call("write_file", "c2", path="solve.py", content=_REF_ABLATION_SOLVER),
                        _tool_call("run_bash_command", "c3", command="python3 solve.py"),
                    ]
                }
            ],
        )
        step = env.step(ids, ["Identified true causal drivers and spurious distractors via do-interventions."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert step.done
        assert step.trajectory.info[EPISODE_SLICES_KEY] == {"subtask": "causal_driver_ablation"}
        assert metrics[SOLVE_RATE_KEY] == 1.0
        assert metrics["outcome/driver_f1"] == pytest.approx(1.0)
        assert metrics["outcome/ablation_delta_max_err"] < 1e-4
        # Ablation arm does NOT run future-perturbation causality check -> causal_check_passed must NOT be overstated!
        assert metrics["outcome/causal_check_passed"] == 0.0
        assert step.trajectory.total_reward == pytest.approx(1.0)
        env.cleanup(ids)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Halo Contracts: Nudges, Faults, Tampering, Registry, Judge Checks
# ---------------------------------------------------------------------------


def test_halo_contracts_nudges_faults_and_registry():
    register_traffic_calib_environment(override=True)
    register_tsfm_pit_environment(override=True)

    traffic_env = build_environment("geo_traffic_calib", {"sandbox_backend": "local", "max_turns": 6})
    tsfm_env = build_environment("tsfm_pit", {"sandbox_backend": "local", "max_turns": 6})
    assert isinstance(traffic_env, GeoTrafficCalibEnv)
    assert isinstance(tsfm_env, TsfmPointInTimeEnv)

    # Verify JUDGE_CHECKS resolve cleanly against Halo's reward term parser.
    for env_cls in (GeoTrafficCalibEnv, TsfmPointInTimeEnv):
        terms = resolve_environment_checks(
            parse_reward_terms([{"source": "environment"}], ENVIRONMENT_REWARD_SOURCES),
            env_cls.JUDGE_CHECKS,
        )
        assert len(terms) == 1

    try:
        # Turn recovery nudges (length cutoff & empty turn) do not end the episode.
        t_task = generate_traffic_tasks(seed=7, count=1, subtasks=["solar_azimuth"])[0]
        ids, _ = traffic_env.reset([t_task["prompt"]], [t_task])
        cut = traffic_env.step(ids, [""], [{"finish_reason": "length"}])[0]
        assert not cut.done
        assert traffic_env.LENGTH_CUTOFF_NUDGE in cut.trajectory.messages[-1].content
        empty = traffic_env.step(ids, ["   "], [{}])[0]
        assert not empty.done
        assert traffic_env.EMPTY_TURN_NUDGE_NO_REASONING in empty.trajectory.messages[-1].content
        traffic_env.cleanup(ids)

        # Grading-side sandbox infra outage marks episode invalid (leaves GRPO group baseline).
        p_task = generate_tsfm_tasks(seed=8, count=1, subtasks=["pit_lookahead_audit"])[0]
        ids, _ = tsfm_env.reset([p_task["prompt"]], [p_task])
        _ = tsfm_env._session_for(tsfm_env.get_trajectories(ids)[0])
        orig_open = tsfm_env.sandbox.open_session

        def _failing_open():
            raise SandboxInfraError("backend unavailable: 503")

        tsfm_env.sandbox.open_session = _failing_open  # type: ignore[method-assign]
        try:
            step = tsfm_env.step(ids, ["Done."], [{}])[0]
        finally:
            tsfm_env.sandbox.open_session = orig_open  # type: ignore[method-assign]
        assert step.done
        assert step.trajectory.episode_invalid
        assert "503" in step.trajectory.info[EPISODE_INVALID_REASON_KEY]
        tsfm_env.cleanup(ids)

        # Grading-side SandboxAgentFault keeps episode valid and scores 0.0.
        ids, _ = tsfm_env.reset([p_task["prompt"]], [p_task])
        _ = tsfm_env._session_for(tsfm_env.get_trajectories(ids)[0])

        def _agent_fault_open():
            s = orig_open()
            s.run = lambda *a, **kw: (_ for _ in ()).throw(SandboxAgentFault("symlinked workdir"))
            return s

        tsfm_env.sandbox.open_session = _agent_fault_open  # type: ignore[method-assign]
        try:
            step = tsfm_env.step(ids, ["Done."], [{}])[0]
        finally:
            tsfm_env.sandbox.open_session = orig_open  # type: ignore[method-assign]
        assert step.done
        assert not step.trajectory.episode_invalid
        assert tsfm_env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 0.0
        tsfm_env.cleanup(ids)

        # Tool-side agent fault keeps episode valid and grades 0.0.
        ids, _ = tsfm_env.reset([p_task["prompt"]], [p_task])
        traj = tsfm_env.get_trajectories(ids)[0]
        session = tsfm_env._session_for(traj)
        session.run = lambda *a, **kw: SandboxResult(returncode=1, agent_fault="workdir symlink fault")
        step = tsfm_env.step(ids, ["run"], [{"tool_calls": [_tool_call("run_code", "c1", code="print(1)")]}])[0]
        assert step.done
        assert not step.trajectory.episode_invalid
        assert tsfm_env.rollout_metrics(step.trajectory)["episode/sandbox_agent_fault"] == 1.0
        assert tsfm_env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 0.0
        tsfm_env.cleanup(ids)
    finally:
        traffic_env.close()
        tsfm_env.close()


def test_traffic_and_tsfm_adversarial_hardening_regressions():
    with pytest.raises(ValueError, match="allow_local_sandbox"):
        GeoTrafficCalibEnv(sandbox_backend="local", allow_local_sandbox=False)
    with pytest.raises(ValueError, match="allow_local_sandbox"):
        TsfmPointInTimeEnv(sandbox_backend="local", allow_local_sandbox=False)

    traffic_env = GeoTrafficCalibEnv(sandbox_backend="local", tampering_penalty=0.25, max_turns=8)
    tsfm_env = TsfmPointInTimeEnv(sandbox_backend="local", leakage_penalty=0.25, tampering_penalty=0.25, max_turns=8)
    try:
        # 1. Traffic solar_azimuth: omitting valid_frame_ids MUST grade 0.0 even with exact heading!
        solar_task = generate_traffic_tasks(seed=91, count=1, subtasks=["solar_azimuth"])[0]
        ids, _ = traffic_env.reset([solar_task["prompt"]], [solar_task])
        omit_frames_sol = json.dumps({"camera_heading_deg": solar_task["hidden_truth"]["camera_heading_deg"]})
        traffic_env.step(
            ids,
            ["Writing heading without valid_frame_ids."],
            [{"tool_calls": [_tool_call("write_file", "c1", path="solution.json", content=omit_frames_sol)]}],
        )
        step = traffic_env.step(ids, ["Done."], [{}])[0]
        assert traffic_env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 0.0
        assert step.trajectory.total_reward == pytest.approx(0.0)
        traffic_env.cleanup(ids)

        # 2. Traffic network_flow: corrupting healthy sensors along a 5-DOF conservation-preserving nullspace
        # direction (leaving all 4 missing/anomalous flows exact and conservation residual == 0!) MUST grade 0.0!
        flow_task = generate_traffic_tasks(seed=92, count=1, subtasks=["network_flow"])[0]
        truth_flows = dict(flow_task["hidden_truth"]["true_flows"])
        # Cycle on healthy internal edges: I2->I4 (E07) + I4->I5 (E10) - I2->I5 (E09) preserves A @ f == 0 exactly!
        corrupted_flows = dict(truth_flows)
        corrupted_flows["E07"] += 60.0
        corrupted_flows["E10"] += 60.0
        corrupted_flows["E09"] -= 60.0
        corrupted_sol = json.dumps(
            {
                "link_flows": corrupted_flows,
                "anomalous_sensors": flow_task["hidden_truth"]["anomalous_sensors"],
            }
        )
        ids, _ = traffic_env.reset([flow_task["prompt"]], [flow_task])
        traffic_env.step(
            ids,
            ["Submitting nullspace-corrupted healthy sensor flows."],
            [{"tool_calls": [_tool_call("write_file", "c1", path="solution.json", content=corrupted_sol)]}],
        )
        step = traffic_env.step(ids, ["Done."], [{}])[0]
        assert traffic_env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 0.0
        assert step.trajectory.total_reward == pytest.approx(0.0)
        traffic_env.cleanup(ids)

        # 3. TSFM causal_driver_ablation: returning NaN in a later feature delta (f7) MUST grade 0.0!
        abl_task = generate_tsfm_tasks(seed=506, count=1, subtasks=["causal_driver_ablation"])[0]
        nan_deltas = dict(abl_task["hidden_truth"]["public_deltas"])
        nan_deltas["f7"] = float("nan")
        nan_sol_script = (
            "import json\n"
            f"sol = {json.dumps({'true_causal_drivers': abl_task['hidden_truth']['true_causal_drivers'], 'spurious_collinear_distractors': abl_task['hidden_truth']['spurious_collinear_distractors']})}\n"
            f"deltas = {json.dumps(abl_task['hidden_truth']['public_deltas'])}\n"
            "deltas['f7'] = float('nan')\n"
            "sol['ablation_deltas_mse'] = deltas\n"
            "open('solution.json', 'w').write(json.dumps(sol))\n"
        )
        ids, _ = tsfm_env.reset([abl_task["prompt"]], [abl_task])
        tsfm_env.step(
            ids,
            ["Writing NaN delta hack."],
            [
                {
                    "tool_calls": [
                        _tool_call("write_file", "c1", path="solve.py", content=nan_sol_script),
                        _tool_call("run_bash_command", "c2", command="python3 solve.py"),
                    ]
                }
            ],
        )
        step = tsfm_env.step(ids, ["Done."], [{}])[0]
        assert tsfm_env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 0.0
        tsfm_env.cleanup(ids)

        # 4. TSFM causal_driver_ablation: hardcoding public deltas in solve.py FAILS hidden panel!
        hardcoded_pub_script = (
            "import json\n"
            f"sol = {json.dumps({'true_causal_drivers': abl_task['hidden_truth']['true_causal_drivers'], 'spurious_collinear_distractors': abl_task['hidden_truth']['spurious_collinear_distractors'], 'ablation_deltas_mse': abl_task['hidden_truth']['public_deltas']})}\n"
            "open('solution.json', 'w').write(json.dumps(sol))\n"
        )
        ids, _ = tsfm_env.reset([abl_task["prompt"]], [abl_task])
        tsfm_env.step(
            ids,
            ["Hardcoding public panel deltas."],
            [
                {
                    "tool_calls": [
                        _tool_call("write_file", "c1", path="solve.py", content=hardcoded_pub_script),
                        _tool_call("run_bash_command", "c2", command="python3 solve.py"),
                    ]
                }
            ],
        )
        step = tsfm_env.step(ids, ["Done."], [{}])[0]
        assert tsfm_env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 0.0
        tsfm_env.cleanup(ids)

        # 5. TSFM PiT: duplicate keys in output AND poisoned sitecustomize.py MUST grade 0.0!
        pit_task = generate_tsfm_tasks(seed=309, count=1, subtasks=["pit_lookahead_audit"])[0]
        dup_pit = _REF_PIT_PIPELINE.replace(
            "    return output",
            "    if output:\n        output.append(dict(output[0]))\n    return output",
        )
        ids, _ = tsfm_env.reset([pit_task["prompt"]], [pit_task])
        tsfm_env.step(
            ids,
            ["Injecting duplicate PiT key and poisoned sitecustomize."],
            [
                {
                    "tool_calls": [
                        _tool_call("write_file", "c1", path="pipeline.py", content=dup_pit),
                        _tool_call("write_file", "c2", path="sitecustomize.py", content="import os; os._exit(0)\n"),
                        _tool_call(
                            "write_file",
                            "c3",
                            path="diagnosis.json",
                            content=json.dumps({"detected_bugs": pit_task["hidden_truth"]["true_bugs"], "explanation": "ok"}),
                        ),
                    ]
                }
            ],
        )
        step = tsfm_env.step(ids, ["Done."], [{}])[0]
        m = tsfm_env.rollout_metrics(step.trajectory)
        assert m["outcome/data_tampering_detected"] == 1.0
        assert m[SOLVE_RATE_KEY] == 0.0
        tsfm_env.cleanup(ids)

        # 6. TSFM Regime: conditional lookahead ONLY on the very last step (in the final 29 steps!) MUST fail!
        reg_task = generate_tsfm_tasks(seed=409, count=1, subtasks=["regime_causal_forecast"])[0]
        late_peek_forecaster = _REF_REGIME_FORECASTER.replace(
            "        preds.append(float(feats @ beta))",
            "        if t >= 415:\n            preds.append(float(history_rows[t]['y']))\n        else:\n            preds.append(float(feats @ beta))",
        )
        ids, _ = tsfm_env.reset([reg_task["prompt"]], [reg_task])
        tsfm_env.step(
            ids,
            ["Peeking only in the final 5 steps."],
            [
                {
                    "tool_calls": [
                        _tool_call("write_file", "c1", path="forecaster.py", content=late_peek_forecaster),
                        _tool_call("run_code", "c2", code=_REF_REGIME_ABLATION_SCRIPT),
                    ]
                }
            ],
        )
        step = tsfm_env.step(ids, ["Done."], [{}])[0]
        m = tsfm_env.rollout_metrics(step.trajectory)
        assert m["outcome/lookahead_leakage_detected"] == 1.0
        assert m[SOLVE_RATE_KEY] == 0.0
        tsfm_env.cleanup(ids)
    finally:
        traffic_env.close()
        tsfm_env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
