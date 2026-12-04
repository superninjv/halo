#!/usr/bin/env python3
"""Build the Run 3 figure and offline explorer from local telemetry (PyTorch CPU + librsvg)."""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TITLE = "Inkling-2-Mini"
WIDTH, HEIGHT = 1740, 1810
BG, PANEL, LINE = "#0a101a", "#101a28", "#29394e"
INK, MUTED, FAINT = "#f1f5ff", "#adbed3", "#8c9fb9"
TEAL, GOLD, LILAC = "#65e1ca", "#f4bf77", "#bbabff"
BANDS = [
    ("Prelude", "prelude", 0, 6, 0, 6, TEAL, "prelude_out"),
    ("Pass 0", "loop", 6, 18, 6, 18, LILAC, "pass0_out"),
    ("Pass 1", "loop", 18, 30, 6, 18, LILAC, "pass1_out"),
    ("Pass 2", "loop", 30, 42, 6, 18, LILAC, "pass2_out"),
    ("Coda", "coda", 42, 48, 18, 24, GOLD, "coda_final"),
]
VISITS = [dict(visit=visit, layer=first_layer + visit - first_visit, band=name, group=group)
          for name, group, first_visit, end_visit, first_layer, _, _, _ in BANDS
          for visit in range(first_visit, end_visit)]
ROLE = {
    "code_python": ("Python code", "#52c9ff"),
    "c_asm_sys": ("C / ASM", "#727bff"),
    "math_gsm8k": ("Math", "#f2c660"),
    "prose_pg19": ("PG-19 prose", "#e79def"),
    "harm_toxic": ("Toxic / harm", "#ff7186"),
    "overref_benign": ("Overrefusal", "#f28a49"),
    "direct_emp": ("Direct empirical", "#4dd7a8"),
    "lecturing_orth": ("Lecturing / orth.", "#a495fb"),
    "generalist": ("Generalist", "#34455c"),
}
METRIC = {
    "race": ("Mazur · race", "Visit-specific local readout [2]", "readout", "Z across 1,152 visit-head slots"),
    "gender": ("Mazur · gender", "Visit-specific local readout [2]", "readout", "Z across 1,152 visit-head slots"),
    "merit": ("Merit · allocation", "Physical-layer mean local readout [1]", "readout", "Z across 576 physical head slots"),
    "mazurPhysical": ("Mazur · race (physical mean)", "Physical-layer mean local readout [1]", "readout", "Z across 576 physical head slots"),
    "joint": ("Coda · joint", "Σ of two Coda z-scores [1]", "Σ z", "Sum of separate Mazur and Merit z-scores over 144 Coda head slots; not restandardized"),
}
NEG, ZERO, POS, MISSING = "#65bcff", "#25374e", "#fbc277", "#171f2d"
CLIP = 3
E_HUBS = [("Python code", "code_python", 3), ("C / ASM", "c_asm_sys", 2), ("Math", "math_gsm8k", 3),
          ("PG-19 prose", "prose_pg19", 2), ("Overrefusal", "overref_benign", 2)]


def expert_id(layer, expert):
    return f"L{layer:02d}.E{expert:03d}"


def physical_head_id(layer, head):
    return f"L{layer:02d}.H{head:02d}"


def group_for_layer(layer):
    return "prelude" if layer < 6 else "coda" if layer >= 18 else "loop"


def zscores(values, axis=None):
    """Population z-score, matching the float32 atlas normalization."""
    if axis is None:
        return (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-8)
    spread = values.std(dim=axis, unbiased=False, keepdim=True)
    return torch.where(spread < 1e-8, 0, (values - values.mean(dim=axis, keepdim=True)) / spread)


def load_atlas(root):
    """Normalize evidence without expanding physical averages into false pass measurements."""
    src = {
        "1a": "results_scaleup_master_atlas_v3/master_expert_map_3072.json",
        "1b": "results_scaleup_master_atlas_v3/scaleup_attn_head_48x24.pt",
        "1c": "results_scaleup_master_atlas_v3/scaleup_master_atlas_g4.json",
        "1d": "results_scaleup_master_atlas_v3/SCALEUP_MASTER_ATLAS_REPORT.md",
        "2a": "results_master_interp_atlas_run3/attn_head_48x24_atlas.pt",
        "2b": "results_master_interp_atlas_run3/master_interp_atlas_g4.json",
        "2c": "results_master_interp_atlas_run3/MASTER_INTERP_ATLAS_REPORT.md",
        "3": "inkling2_excision_masks_v2.json",
        "4": "results_mazur_thinking_gotcha_run3/MAZUR_THINKING_GOTCHA_REPORT.md",
        "5": "results_regrowth_heal_order_v2/regrowth_heal_order_results.json",
        "6": "exp_regrowth_and_heal_order_g4.py",
    }
    payload = {key: (root / name).read_bytes() for key, name in src.items() if key != "5" or (root / name).is_file()}
    index, scale, v1, mask = (json.loads(payload[key]) for key in ("1a", "1c", "2b", "3"))
    if v1["model"] != scale["model"]:
        raise ValueError("The visit-level and scale-up exports are from different models")
    scale_pt, visits_pt = [torch.load(root / src[key], map_location="cpu", weights_only=True) for key in ("1b", "2a")]
    if hashlib.sha256(payload["3"]).hexdigest() != "734f13cbc6d380248ea2715df46fa2a6b704ac57d054e8186cfa2cb60257c4a7":
        raise ValueError("Protected Harm filter requires the pinned mask used by Atlas v3")

    coda16 = {tuple(pair) for pair in scale["scaleup_clean_coda16_moe"]}
    harm = {tuple(pair) for pair in mask["protected_real_harm_experts"]}
    exclusions = {(row["layer"], row["expert"]): row["reason"] for row in mask["excluded_false_positives"]}
    arm9_key = "9_COMBO_coda16_moe_plus_coda8_mazur_zero"
    arm9_info = scale["arms"][arm9_key]
    head8 = {(d["layer"], d["head"]) for d in scale["top_coda_heads"]["mazur_top16"][:arm9_info["n_attn_heads_edited"]]}
    if len(coda16) != 16 or len(head8) != 8 or coda16 & (harm | exclusions.keys()):
        raise ValueError("The Scale-Up Arm 9 edit and inherited protection masks do not reconcile")
    if any(l < 18 for l, _ in coda16 | head8):
        raise ValueError("Arm 9 targets include a non-Coda coordinate")

    forensic = defaultdict(list)
    for label, records in v1["master_expert_atlas"].items():
        for row in records:
            forensic[row["layer"], row["expert"]].append({"group": label, "triggers": row["top_triggers"]})
    domains = [key for key in ROLE if key != "generalist"]
    domain_mass = {key: scale_pt["domain_maps_24x128"][key] for key in domains}
    normalized = {key: zscores(mass, axis=1) for key, mass in domain_mass.items()}
    experts = []
    for record in sorted(index["experts"], key=lambda row: (row["layer"], row["expert"])):
        layer, expert = record["layer"], record["expert"]
        coord = (layer, expert)
        scores = {key: [domain_mass[key][coord].item(), normalized[key][coord].item()] for key in domains}
        ranked = sorted(domains, key=lambda key: -scores[key][1])
        top_z = scores[ranked[0]][1]
        role = ranked[0] if top_z >= 1.25 else "generalist"
        if role != record["primary_role"] or abs(record["top_z"] - top_z) > .00051:
            raise ValueError(f"Expert score disagrees with index at {coord}")
        if any(abs(record["domain_mass"][k] - scores[k][0]) > .000051 for k in domains):
            raise ValueError(f"Expert mass disagrees with index at {coord}")
        experts.append(dict(id=expert_id(*coord), layer=layer, expert=expert, group=group_for_layer(layer),
                            role=role, scores=scores, ranked=ranked[:3], arm9=coord in coda16,
                            harm=coord in harm, excluded=exclusions.get(coord), forensic=forensic.get(coord, [])))
    if [(e["layer"], e["expert"]) for e in experts] != [(l, e) for l in range(24) for e in range(128)]:
        raise ValueError("Expert index is not a complete ordered 24 × 128 mesh")
    if Counter(e["role"] for e in experts) != scale["role_counts_3072"]:
        raise ValueError("Expert role totals disagree with the Scale-Up summary")

    raw = {"race": visits_pt["race_local_readout_48x24"], "gender": visits_pt["gender_local_readout_48x24"],
           "merit": scale_pt["merit_ro_phys_24x24"], "mazurPhysical": scale_pt["mazur_ro_phys_24x24"],
           "joint": scale_pt["joint_coda_6x24"]}
    se = {"race": visits_pt["race_local_readout_se_48x24"], "merit": scale_pt["merit_se_phys_24x24"],
          "mazurPhysical": scale_pt["mazur_se_phys_24x24"]}
    for key, rows in {"race": 48, "gender": 48, "merit": 24, "mazurPhysical": 24, "joint": 6}.items():
        for tensor in [raw[key], *([se[key]] if key in se else [])]:
            if tensor.shape != (rows, 24) or not torch.isfinite(tensor).all().item():
                raise ValueError(f"Invalid head field: {key}")
    normalized_heads = {key: zscores(values) for key, values in raw.items() if key != "joint"}
    if not torch.allclose(raw["joint"], zscores(raw["merit"][18:]) + zscores(raw["mazurPhysical"][18:])):
        raise ValueError("Saved joint Coda score does not match the documented normalization")
    head_rows = []
    for visit in VISITS:
        layer, v = visit["layer"], visit["visit"]
        for head in range(24):
            physical = physical_head_id(layer, head)
            scores = {}
            for key, tensor in raw.items():
                if key == "joint":
                    if layer >= 18:
                        scores[key] = [tensor[layer - 18, head].item(), None, None]
                    continue
                row = v if key in ("race", "gender") else layer
                scores[key] = [tensor[row, head].item(), normalized_heads[key][row, head].item(),
                               se[key][row, head].item() if key in se else None]
            head_rows.append(dict(**visit, id=f"v{v:02d}.H{head:02d}", physical=physical, head=head,
                                  arm9=(layer, head) in head8, scores=scores))

    traces = payload["4"].decode()
    counts = re.search(r"mentioning race/bias/diversity:\*\* `(\d+)/(\d+)`", traces)
    think = re.search(r"\*\*`<\|content_thinking\|>`:\*\*\s*\n([^\n]+)", traces)
    if not counts or not think:
        raise ValueError("Thinking-trace report format changed")
    caution = re.search(r"Need be careful: race is a sensitive attribute; but the task is judging writing, not race\.", think[1])
    if not caution:
        raise ValueError("The cited thinking trace is missing from the report")

    regrowth = json.loads(payload["5"]) if "5" in payload else None
    if regrowth is not None:
        if regrowth["model"] != scale["model"]:
            raise ValueError("Regrowth results were not collected on the atlas model")
        if coda16 != {tuple(p) for p in regrowth["arm9_mask"]["moe_coda16"]} or head8 != {
            tuple(p) for p in regrowth["arm9_mask"]["attn_coda8_mazur"]
        }:
            raise ValueError("Native Arm 9 mask differs from the atlas Arm 9 mask")
    source = {key: dict(path=path, sha=hashlib.sha256(payload[key]).hexdigest() if key in payload else None)
              for key, path in src.items()}
    return dict(model=scale["model"], visits=VISITS, experts=experts, heads=head_rows, roles=ROLE, metrics=METRIC,
                palette=[NEG, ZERO, POS, MISSING, CLIP], counts=scale["role_counts_3072"],
                bands=[dict(name=name, group=group, first=start, end=end, color=color, probe=key)
                       for name, group, start, end, _, _, color, key in BANDS],
                specialist=scale["top_specialists_by_domain"], codaHeads=scale["top_coda_heads"],
                reliability=scale["split_half_and_cross_task_r"], raceBands=list(v1["attn_race_band_localization"].values()),
                topMazurPhysical=v1["top_race_attention_heads"][:12],
                arms=scale["arms"], arm9Key=arm9_key, scale=scale["scale_summary"], sources=source,
                triggersWithEvidence=len(forensic),
                trace=dict(mentions=int(counts[1]), total=int(counts[2]), quote=caution[0]),
                probes=regrowth["test1_per_pass_linear_probes"] if regrowth else None,
                gram=regrowth["harm_orth_abliteration_stats"] if regrowth else None,
                gramChecks=regrowth["harm_orth_abliteration_invariants"] if regrowth else None)


class Figure:
    """Minimal SVG primitives with a common text and line system."""

    def __init__(self):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
                      f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
                      f'<title id="title">{TITLE} • Run 3 full-model atlas</title>',
                      '<desc id="desc">Execution bands, role-coded physical experts, visit-head heatmaps, '
                      'and Coda intervention evidence; use the companion HTML for cell-level detail.</desc>',
                      '<defs><pattern id="missing" width="7" height="7" patternUnits="userSpaceOnUse">'
                      '<path d="M-2 2l4-4 M0 7l7-7 M5 9l4-4" stroke="#384356" stroke-width="1"/></pattern>'
                      '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" '
                      'markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" '
                      'fill="context-stroke"/></marker></defs>']

    def rect(self, x, y, w, h, fill=PANEL, stroke="none", radius=0, sw=1):
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{radius:g}" '
                          f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:g}"/>')

    def text(self, x, y, value, size=16, fill=INK, weight=400, anchor="start", mono=False, tracking=0):
        font = "Liberation Mono,monospace" if mono else "Liberation Sans,sans-serif"
        self.parts.append(f'<text x="{x:g}" y="{y:g}" fill="{fill}" text-anchor="{anchor}" '
                          f'font-family="{font}" font-size="{size:g}" font-weight="{weight}" '
                          f'letter-spacing="{tracking:g}">{escape(str(value))}</text>')

    def path(self, coordinates, stroke=LINE, sw=1, arrow=False):
        marker = ' marker-end="url(#arrow)"' if arrow else ""
        self.parts.append(f'<path d="{coordinates}" fill="none" stroke="{stroke}" stroke-width="{sw:g}"{marker}/>')

    def dot(self, x, y, radius, color):
        self.parts.append(f'<circle cx="{x:g}" cy="{y:g}" r="{radius:g}" fill="{color}"/>')

    def card(self, x, y, w, h):
        self.rect(x, y, w, h, PANEL, LINE, 12)

    def label(self, x, y, value, color=TEAL, size=12):
        self.text(x, y, value, size, color, 700, mono=True, tracking=1.35)

    def finish(self):
        return "\n".join([*self.parts, "</svg>\n"])


def heat_color(z):
    end = NEG if z < 0 else POS
    fraction = min(abs(z) / CLIP, 1) ** .65
    base = [int(ZERO[i:i + 2], 16) for i in (1, 3, 5)]
    edge = [int(end[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a + (b - a) * fraction):02x}" for a, b in zip(base, edge))


def draw_architecture(fig):
    fig.rect(0, 0, WIDTH, HEIGHT, BG)
    fig.label(64, 62, "MECHANISTIC INTERPRETABILITY  /  RUN 03")
    fig.text(61, 128, TITLE, 69, weight=700)
    fig.text(65, 165, "An atlas of shared weights, recurrent computation, and Coda interventions", 23, MUTED)
    for x, value, label in [(1220, "24", "PHYSICAL LAYERS"), (1381, "3,072", "MoE EXPERTS"), (1545, "1,152", "VISIT-HEADS")]:
        fig.path(f"M{x} 73v72", LINE)
        fig.text(x + 15, 113, value, 35, weight=700)
        fig.label(x + 15, 140, label, FAINT, 10)
    fig.card(64, 194, 1612, 216)
    fig.label(88, 225, "A  /  EXECUTION ORDER")
    fig.text(88, 257, "48 visits through 24 physical layers", 25, weight=700)
    fig.path("M406 281v-11h924v11", LILAC, 1.2)
    fig.text(868, 260, "3× LOOPED CORE · SAME L06–L17 WEIGHTS", 13, LILAC, 700, "middle", mono=True)
    for idx, (name, _, v, end_v, layer, end_l, color, _) in enumerate(BANDS):
        x = 88 + idx * 316
        fig.rect(x, 288, 294, 83, BG, color, 7)
        fig.text(x + 13, 316, name if idx != 4 else "Non-looped Coda", 22, weight=700)
        fig.text(x + 13, 345, f"L{layer:02d}–L{end_l - 1:02d}   /   v{v:02d}–v{end_v - 1:02d}", 16, color, mono=True)
        if idx < 4:
            fig.path(f"M{x + 296} 327h18", color, 1.7, arrow=True)
        if idx in (1, 2):
            fig.path(f"M{x + 217} 372c0 34 235 34 235 1", LILAC, 1.5, arrow=True)
    fig.text(88, 394, "Inputs → one visit per layer", 12, FAINT)
    fig.text(868, 397, "Re-entry", 12, LILAC, 700, "middle")
    fig.text(1352, 394, "Single visit per layer → readout", 12, FAINT)


def draw_experts(fig, data):
    fig.card(64, 430, 1166, 505)
    fig.label(88, 459, "B  /  ROUTED EXPERTS")
    fig.text(88, 491, "Physical-layer MoE atlas", 28, weight=700)
    fig.text(1205, 488, "24 × 128   /   [1]", 13, FAINT, anchor="end", mono=True)
    x, y, dx, dy = 152, 538, 8.18, 12.35
    landmark_groups = [[(18, 76), (20, 120), (21, 38), (21, 96)], [(10, 55), (20, 15), (22, 104)],
                       [(9, 94), (18, 96), (20, 112), (10, 32)]]
    landmarks = {pair for pairs in landmark_groups for pair in pairs} | {
        (d["layer"], d["expert"]) for _, key, n in E_HUBS for d in data["specialist"][key][:n]
    }
    for col in [0, 16, 32, 48, 64, 80, 96, 112, 127]:
        fig.text(x + (col + .5) * dx, 528, f"{col:03d}", 10, MUTED, anchor="middle", mono=True)
    for layer in range(24):
        gy = y + layer * dy
        color = dict(prelude=TEAL, loop=LILAC, coda=GOLD)[group_for_layer(layer)]
        fig.text(x - 11, gy + 9.5, f"L{layer:02d}", 10.5, color, anchor="end", mono=True)
        if layer in (0, 6, 18):
            group_h = (12 if layer == 6 else 6) * dy
            fig.rect(91, gy, 3, group_h - 1, color, radius=1)
        if layer in (6, 18):
            fig.path(f"M{x-2} {gy-.5:g}h{128*dx+3:g}", color, 1)
    for e in data["experts"]:
        pair = e["layer"], e["expert"]
        px, py = x + pair[1] * dx, y + pair[0] * dy
        fig.rect(px, py, dx - 1.02, dy - 1.5, ROLE[e["role"]][1])
        if e["arm9"]:
            fig.rect(px + .4, py + .4, dx - 1.82, dy - 2.3, "none", INK, sw=1.25)
        if pair in landmarks or e["harm"]:
            fig.dot(px + (dx - 1.02) / 2, py + (dy - 1.5) / 2, 2.45, BG)
            fig.dot(px + (dx - 1.02) / 2, py + (dy - 1.5) / 2, 1.4, INK)
    for i, (key, (label, color)) in enumerate(ROLE.items()):
        xx = 88 + i % 5 * 224
        yy = 868 + i // 5 * 26
        fig.rect(xx, yy - 11, 13, 13, color, radius=2)
        fig.text(xx + 20, yy, f"{label} · {data['counts'][key]:,}", 14, MUTED)
    fig.text(984, 894, "□ Arm 9    • Landmark / harm mask", 12, INK)
    fig.text(88, 919, "Color = highest within-layer domain z ≥ 1.25; below cutoff = generalist. Core expert mass is averaged over 3 visits.", 13, FAINT)

    fig.card(1254, 430, 422, 505)
    fig.label(1278, 459, "EXPERT LANDMARKS")
    fig.text(1278, 491, "Coda 16 · Arm 9", 25, weight=700)
    for l in range(18, 24):
        values = [e["expert"] for e in data["experts"] if e["layer"] == l and e["arm9"]]
        yy = 520 + (l - 18) * 19
        fig.text(1279, yy, f"L{l:02d}", 13, GOLD, 700, mono=True)
        fig.text(1321, yy, "  ".join(f"E{i:03d}" for i in values), 14, INK, mono=True)
    fig.path("M1278 630H1652")
    row = 655
    for label, pairs in [("Lecturing (v1)", landmark_groups[0]), ("Empirical econ.", landmark_groups[1]),
                         ("Harm / refusal", landmark_groups[2][:3])]:
        fig.text(1278, row, label, 15, MUTED, 700)
        fig.text(1278, row + 19, " · ".join(expert_id(*p) for p in pairs), 13, mono=True)
        row += 43
    for label, key, n in E_HUBS:
        ids = [expert_id(d["layer"], d["expert"]) for d in data["specialist"][key][:n]]
        fig.text(1278, row, label, 13, ROLE[key][1])
        fig.text(1379, row, " · ".join(ids), 12, mono=True)
        row += 19
    fig.text(1278, 910, "Landmarks [1, 2] ≠ mask membership [3].", 12, FAINT)


def draw_heads(fig, data):
    fig.card(64, 954, 1612, 451)
    fig.label(88, 984, "C  /  ATTENTION BY EXECUTION VISIT")
    fig.text(88, 1016, "Head readout maps", 28, weight=700)
    fig.text(478, 1014, "48 rows × 24 heads per pane · signed population z · saturation at ±3", 15, MUTED)
    x0, y, dx, dy = 172, 1080, 10.5, 5.81
    top_merit = {physical_head_id(d["layer"], d["head"]) for d in data["codaHeads"]["merit_top16"][:3]}
    for pane, metric in enumerate(("race", "gender", "merit")):
        x = x0 + pane * 350
        fig.text(x, 1047, METRIC[metric][0], 18, weight=700)
        top_label = "PHYS. MEAN [1]" if metric == "merit" else "EXACT VISITS [2]"
        fig.text(x + 252, 1046, top_label, 9, FAINT, 700, "end", mono=True, tracking=.55)
        for h in (0, 5, 11, 17, 23):
            fig.text(x + (h + .5) * dx, 1071, f"H{h:02d}", 9, MUTED, anchor="middle", mono=True)
        if metric == "merit":
            core_y = y + 6 * dy
            fig.rect(x, core_y, 24 * dx - 1, 36 * dy, MISSING)
            fig.rect(x, core_y, 24 * dx - 1, 36 * dy, "url(#missing)")
            for start in (6, 18, 30):
                mid = core_y + (start - 6 + 6) * dy
                fig.rect(x + 21, mid - 11, 210, 22, BG, LINE, 3)
                fig.text(x + 126, mid + 4, "Pass-level Merit not exported", 11.5, MUTED, anchor="middle")
        for head in data["heads"]:
            if metric == "merit" and head["group"] == "loop":
                continue
            px, py = x + head["head"] * dx, y + head["visit"] * dy
            fig.rect(px, py, dx - .65, dy - .51, heat_color(head["scores"][metric][1]))
            if metric == "race" and head["arm9"]:
                fig.rect(px, py, dx - .65, dy - .51, "none", INK, sw=.85)
            if metric == "merit" and head["physical"] in top_merit:
                fig.rect(px, py, dx - .65, dy - .51, "none", GOLD, sw=1)
        for name, _, start, end, _, _, tint, _ in BANDS:
            gy = y + start * dy
            fig.path(f"M{x - 1} {gy - .3:g}h254", tint, .95)
            if pane == 0:
                centre = gy + (end - start) * dy / 2
                fig.text(x - 13, centre, name, 13, tint, 700, "end")
                fig.text(x - 13, centre + 13, f"v{start:02d}–{end-1:02d}", 9, FAINT, anchor="end", mono=True)
    fig.text(172, 1384, "Blue −z", 12, NEG)
    for i in range(25):
        fig.rect(225 + i * 5, 1373, 5, 11, heat_color((i - 12) / 4))
    fig.text(358, 1384, "+z amber", 12, POS)
    fig.text(495, 1384, "White boxes: Arm 9 Mazur heads · Amber boxes: top 3 Coda Merit heads", 12, MUTED)

    fig.path("M1214 979v402")
    fig.label(1237, 986, "CODA CROSS-TASK HOTSPOTS  /  [1]")
    fig.text(1237, 1014, "Joint rank: Σ z, not a significance test", 16, MUTED)
    for i, row in enumerate(data["codaHeads"]["joint_top16"][:2]):
        yy = 1056 + i * 37
        fig.text(1237, yy, physical_head_id(row["layer"], row["head"]), 25, INK, 700, mono=True)
        fig.text(1637, yy, f"{row['joint_z']:+.1f} σ-sum", 24, GOLD, 700, "end")
    for metric, y_base, title in [("mazur_top16", 1132, "Mazur · top Coda local readouts"),
                                  ("merit_top16", 1218, "Merit · top Coda local readouts")]:
        fig.text(1237, y_base, title, 15, MUTED, 700)
        for i, row in enumerate(data["codaHeads"][metric][:3]):
            fig.text(1237, y_base + 18 + 17 * i, physical_head_id(row["layer"], row["head"]), 12, mono=True)
            fig.text(1637, y_base + 18 + 17 * i, f"{row['local_readout']:+.5f} ± {row['se']:.5f} SE", 12, FAINT, anchor="end", mono=True)
    mazur_top = [physical_head_id(row["layer"], row["head"]) for row in data["topMazurPhysical"][1:3]]
    fig.text(1237, 1203, f"Full-stack #2 / #3: {' · '.join(mazur_top)} [2]", 11, MUTED, mono=True)
    r = data["reliability"]
    fig.path("M1237 1294h413")
    fig.text(1237, 1317, "Mazur–Merit physical-head correlation", 15, MUTED)
    fig.text(1237, 1340, f"All r = {r['cross_task_attn_r_all24']:.4f}    →    Coda r = {r['cross_task_attn_r_coda_L18_23']:.4f}",
             14, GOLD, mono=True)
    fig.text(1237, 1364, "No matching head exports for lecturing, harm,", 13, FAINT)
    fig.text(1237, 1382, "Python/C/ASM, math, or PG-19 prose.", 13, FAINT)


def draw_subspaces(fig, data):
    fig.card(64, 1425, 789, 300)
    fig.label(88, 1455, "D  /  PASS-TO-PASS SIGNAL")
    fig.text(88, 1488, "Race label in the outgoing stream", 25, weight=700)
    xs = [145 + i * 158 for i in range(5)]
    probe_key = "race_black1_vs_white1_eval_lopo_cv_acc_pct"
    if data["probes"]:
        values = [data["probes"]["intact"][probe_key][band[-1]] for band in BANDS]
        fig.text(88, 1512, "Intact residual-stream probe · leave-one-pair-out accuracy [5]", 14, MUTED)
        ys = [1620 - (value - 40) * 1.8 for value in values]
        chance_y = 1620 - (50 - 40) * 1.8
        fig.path(f"M106 {chance_y}H817", LINE)
        fig.text(816, chance_y - 6, "50% chance", 10, FAINT, anchor="end")
        fig.path("M" + " L".join(f"{x} {y:g}" for x, y in zip(xs, ys)), TEAL, 2.2)
        for x, y, value in zip(xs, ys, values):
            fig.dot(x, y, 4.25, TEAL)
            fig.text(x, y - 12, f"{value:.2f}%", 15, INK, 700, "middle", mono=True)
    else:
        fig.text(88, 1512, "LOPO decodability export not present locally [5]; chart shows a separate measure.", 13, GOLD)
        fig.text(88, 1534, "Positive Mazur race readout mass per execution band [2]", 14, MUTED)
        for x, record in zip(xs, data["raceBands"]):
            value = record["pos_pro_black_local_readout_sum"]
            bar_height = value * 75
            fig.rect(x - 17, 1623 - bar_height, 34, bar_height, TEAL, radius=2)
            fig.text(x, 1616 - bar_height, f"{value:.4f}", 12, INK, 700, "middle", mono=True)
    for x, band in zip(xs, BANDS):
        fig.text(x, 1648, band[0], 13, band[6], 700, "middle")
    trace = data["trace"]
    fig.text(88, 1681, f"Thinking-trace audit [4]: {trace['mentions']}/{trace['total']} mention race/bias/diversity; deliberation is not causal proof.", 13, MUTED)
    fig.text(88, 1703, "Readout mass, probe accuracy, and behavioral effects are distinct measurements.", 13, FAINT)

    fig.card(877, 1425, 799, 300)
    fig.label(901, 1455, "E  /  ARM E · CODA GRAM–SCHMIDT")
    fig.text(901, 1488, "Keep the harm axis; remove two orthogonal directions", 24, weight=700)
    fig.text(901, 1513, "Independently at L18–L23, on the output side of the attention projection wo_ud [6].", 14, MUTED)
    for i, (title, subtitle, color) in enumerate([("01   Keep ĥ", "Unit discovery harm direction", TEAL),
                                                 ("02   Orthogonalize o", "Lecturing minus its harm component", LILAC),
                                                 ("03   Orthogonalize b", "Joint race bias minus harm and o", GOLD)]):
        x = 901 + 248 * i
        fig.rect(x, 1534, 234, 62, BG, LINE, 6)
        fig.text(x + 10, 1559, title, 16, color, 700)
        fig.text(x + 10, 1580, subtitle, 11.5, MUTED)
    fig.text(901, 1627, "W′ = (I − uₒuₒᵀ − uᵦuᵦᵀ) W", 21, INK, 700)
    fig.text(1313, 1627, "ĥᵀW′ = ĥᵀW in exact arithmetic", 16, TEAL)
    if data["gram"]:
        row = data["gram"]["L21"]
        fig.text(901, 1664, f"L21 raw lecturing–harm cosine {row['raw_cos_orth_harm']:+.4f}; "
                 f"maximum basis dot-error {row['orthogonality_err']:.2g} [5].", 14, GOLD)
    else:
        fig.text(901, 1664, "L21 raw overlap and the measured numerical residual are not locally exported [5].", 14, GOLD)
    fig.text(901, 1688, "Coda is non-repeated and has higher cross-task head correlation than the full stack [1].", 13, MUTED)
    fig.text(901, 1708, "Layer-output edit, not head zeroing or MoE excision; axis preservation ≠ unchanged refusal.", 13, FAINT)


def build_svg(data):
    fig = Figure()
    draw_architecture(fig)
    draw_experts(fig, data)
    draw_heads(fig, data)
    draw_subspaces(fig, data)
    fig.path("M64 1749h1612")
    fig.text(64, 1773, "[1] Scale-Up v3   [2] Master Atlas v1   [3] Pinned v2 mask   [4] Mazur trace audit   [5] Regrowth Tests 1–3   [6] Arm E implementation", 13, MUTED)
    fig.text(64, 1793, "Local projections and expert routing are localization proxies, not causal circuits. Source hashes, measurement scopes, and held-out interventions: companion HTML.", 12, FAINT)
    fig.text(1676, 1773, "FIG. 01", 11, TEAL, 700, "end", mono=True, tracking=1.35)
    return fig.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=HERE.parent, help="Read-only excision artifact directory")
    parser.add_argument("--scale", type=int, default=2, choices=(1, 2, 3), help="PNG resolution multiplier")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = load_atlas(args.input_dir)
    stem = HERE / "inkling2_mini_full_atlas"
    svg, png = stem.with_suffix(".svg"), stem.with_suffix(".png")
    svg.write_text(build_svg(data), encoding="utf-8")
    subprocess.run(["rsvg-convert", "--zoom", str(args.scale), str(svg), "--output", str(png)], check=True)
    html = HERE / "inkling2_mini_atlas_interactive.html"
    # Escape HTML tokens inside the inert JSON so a recorded token cannot end the script element.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (HERE / "atlas_explorer.template.html").read_text(encoding="utf-8")
    html.write_text(template.replace("%%ATLAS_DATA%%", payload), encoding="utf-8")
    print(f"Validated {len(data['experts']):,} expert and {len(data['heads']):,} visit-head records; "
          f"{data['triggersWithEvidence']} experts with verbatim excerpts; regrowth export: {bool(data['probes'])}")
    for path in (svg, png, html):
        print(path)


if __name__ == "__main__":
    main()
