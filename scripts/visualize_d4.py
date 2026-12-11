"""d4 report page (CPU only): rates with scene-clustered 95% CIs for d4 / d3 / round 4.

Reads outputs/eval_d4/<set>/<tag>/predictions.json (tags d4, d3, r4; written by scripts/evaluate.py)
and writes one self-contained page: per set and tag the headline rates, the paired difference
d4 - d3 and d4 - r4 per rate, and 12 sample predictions per two-way set. A set or tag without
predictions shows "not run yet"; the page builds with no outputs at all. Frames for the samples come
from the eval json in --data-dir (omitted when absent). Metric logic lives in rover_vlm.eval.

    uv run scripts/visualize_d4.py [--eval-dir outputs/eval_d4] [--out outputs/d4_report.html]
"""

import argparse
import html
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from rover_vlm.eval import (clustered_bootstrap_ci, description_follow, instruction_follow,  # noqa: E402
                            through_obstacle, to_goal_error)
from rover_vlm.overlay import GT_GREY, draw_path, draw_polyline, embed_jpeg, side_by_side  # noqa: E402

_spec = importlib.util.spec_from_file_location("vir", REPO_ROOT / "scripts" / "visualize_instruction_results.py")
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)

TAGS = [("d4", "d4"), ("d3", "d3"), ("r4", "round 4")]
COLORS = {"d4": (42, 120, 214), "d3": (235, 104, 52), "r4": (138, 145, 143)}
N_SAMPLES = 12
# rate key -> (label, higher_is_better, unit_kind); unit_kind: pair | record
SETS = {
    "eval_d4_pairs": ("Two-way pairs, both routes described",
                      {"pair_success": ("pair success", True), "follow_rate": ("follow rate", True),
                       "follow_rate_by_side": ("follow rate", True),          # one row per side found
                       "identical_output": ("identical output on a pair", False),
                       "through_rate": ("through the obstacle", False)}),
    "eval_d4_notext_twoway": ("Two-way frames, no description",
                              {"shorter_rate": ("shorter route (non-ties)", True),
                               "shorter_rate_ties": ("shorter route (ties, side lean only)", None),
                               "through_rate": ("through the obstacle", False)}),
    "eval_d4_d3_text": ("d3 eval, goal and cut text",
                        {"path_error": ("path error (mean point error)", False),
                         "win_vs_line": ("beats the straight line", True),
                         "description_follow": ("description followed (events only)", True)}),
    "eval_d4_d3_notext": ("d3 eval, goal only",
                          {"path_error": ("path error (mean point error)", False),
                           "win_vs_line": ("beats the straight line", True)}),
}
PCT = {"path_error": False}      # every other rate prints as a percentage
# rates over the parsed predictions only (an unparsed one is left out, not a miss): the page shows how many
PARSED_ONLY = {"path_error", "win_vs_line", "through_rate"}
BY_SIDE = "follow_rate_by_side"  # unit_values key prefix: follow_rate_by_side:<side>, one table row per side


# --- numbers (pure) ---

def _scene(r):
    return str((r.get("habitat_meta") or {}).get("scene_id") or "unknown")


def _path(r):
    return (r.get("parsed") or {}).get("path")


def _route(r):
    return _path(r), r["gt"]["path"], r["habitat_meta"]["alt_path"]


def unit_values(set_, rows):
    """{rate: {unit_key: value}} and {unit_key: scene} for one cell's prediction rows.

    Pair-level rates are keyed by pair_id, record-level by record id; the pairs' follow rate also
    per side (f"{BY_SIDE}:<side>"). An unparseable prediction is a miss for follow-type rates and is
    left out of the PARSED_ONLY rates (path error, win rate, through the obstacle)."""
    out, scene = {}, {}

    def put(rate, key, value, r):
        out.setdefault(rate, {})[key] = float(value)
        scene[key] = _scene(r)

    if set_ in ("eval_d4_pairs", "eval_d4_notext_twoway"):
        follows = {}
        for r in rows:
            p, g, a = _route(r)
            follows[r["id"]] = int(bool(p) and instruction_follow(p, g, a)["follows"])
            if p:
                put("through_rate", r["id"], through_obstacle(p, g, a), r)
        if set_ == "eval_d4_pairs":
            by_pair = {}
            for r in rows:
                if r["habitat_meta"].get("pair_id"):
                    by_pair.setdefault(r["habitat_meta"]["pair_id"], []).append(r)
            for k, p in by_pair.items():
                if len(p) == 2:
                    put("pair_success", k, all(follows[r["id"]] for r in p), p[0])
                    put("identical_output", k, p[0].get("generated", "").strip() == p[1].get("generated", "").strip(), p[0])
            for r in rows:
                put("follow_rate", r["id"], follows[r["id"]], r)
                put(f"{BY_SIDE}:{r['habitat_meta'].get('side') or 'unknown'}", r["id"], follows[r["id"]], r)
        else:
            for r in rows:
                rate = "shorter_rate_ties" if r["habitat_meta"].get("tie") else "shorter_rate"
                put(rate, r["id"], follows[r["id"]], r)
    else:
        for r in rows:
            if r.get("metrics") and r.get("gt"):
                err = r["metrics"]["mean_point_error"]
                put("path_error", r["id"], err, r)
                put("win_vs_line", r["id"], err < to_goal_error(r["gt"]), r)
            chk = (r.get("habitat_meta") or {}).get("desc_check")
            if set_ == "eval_d4_d3_text" and chk:
                chk = {**chk, "ending": {"type": "none"}}          # events only: the goal pins the end
                p = _path(r)
                put("description_follow", r["id"], bool(p) and description_follow(p, chk)["follows"], r)
    return out, scene


def rate_ci(values, scene, n=4000):
    """(mean, lo, hi, n_units) of {unit: value} with a scene-clustered 95% interval."""
    keys = sorted(values)
    if not keys:
        return None
    v = [values[k] for k in keys]
    lo, hi = clustered_bootstrap_ci(v, [scene[k] for k in keys], n=n)
    return float(np.mean(v)), lo, hi, len(keys)


def paired_diff_ci(a, b, groups):
    """(mean difference a - b, lo, hi) over the units both dicts hold, scene-clustered 95% CI.

    a, b: {unit: value}; groups: {unit: scene}. Identical inputs give (0, 0, 0). (0, 0, 0) too when
    there is no common unit, and the page prints n so that case is visible."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return 0.0, 0.0, 0.0
    d = np.array([a[k] - b[k] for k in keys], float)
    if not d.any():
        return 0.0, 0.0, 0.0
    lo, hi = clustered_bootstrap_ci(d, [groups[k] for k in keys])
    return float(d.mean()), lo, hi


def load_cells(eval_dir):
    """{(set, tag): predictions rows} for every predictions.json present."""
    cells = {}
    for set_ in SETS:
        for tag, _ in TAGS:
            p = Path(eval_dir) / set_ / tag / "predictions.json"
            if p.exists():
                cells[(set_, tag)] = json.loads(p.read_text())
    return cells


# --- html ---

def fmt(v, rate, signed=False):
    if v is None:
        return "–"
    s = "+" if signed else ""
    return f"{v:{s}.4f}" if rate in PCT else f"{100 * v:{s}.1f}%"


def _cell(ci, rate, unparsed=None):
    """One rate's cell; `unparsed` (PARSED_ONLY rates): how many predictions the rate leaves out."""
    left_out = "" if unparsed is None else f", {unparsed} unparsed left out"
    if ci is None:
        return f'<td class="num">–<span class="small">{left_out}</span></td>'
    v, lo, hi, n = ci
    return (f'<td class="num">{fmt(v, rate)} <span class="small">[{fmt(lo, rate)}, {fmt(hi, rate)}] '
            f'n={n}{left_out}</span></td>')


def table_rows(rates, vals):
    """(rate key, label, higher_is_better) per table row; BY_SIDE becomes one row per side found in vals."""
    for rate, (label, better) in rates.items():
        if rate != BY_SIDE:
            yield rate, label, better
            continue
        sides = {k.split(":", 1)[1] for v, _ in vals.values() for k in v if k.startswith(BY_SIDE + ":")}
        for s in sorted(sides, key=lambda s: (s not in ("left", "right"), s)):
            yield f"{BY_SIDE}:{s}", f"{label}, {s} route", better


def _diff_cell(a, b, groups, rate, better):
    if not a or not b or not (set(a) & set(b)):
        return '<td class="num small">–</td>'
    m, lo, hi = paired_diff_ci(a, b, groups)
    sig = ""
    if better is not None and (lo > 0 or hi < 0):          # interval excludes zero: green if that is the better direction
        sig = "ok" if (lo > 0) == better else "miss"
    return (f'<td class="num"><span class="{sig}">{fmt(m, rate, True)}</span> '
            f'<span class="small">[{fmt(lo, rate, True)}, {fmt(hi, rate, True)}] n={len(set(a) & set(b))}</span></td>')


def set_table(set_, cells):
    title, rates = SETS[set_]
    vals = {tag: unit_values(set_, cells[(set_, tag)]) for tag, _ in TAGS if (set_, tag) in cells}
    if not vals:
        return f'<section><h2>{html.escape(title)}</h2><p class="small">not run yet (no predictions under {set_}/)</p></section>'
    head = "".join(f"<th>{n}</th>" for _, n in TAGS) + "<th>d4 − d3</th><th>d4 − round 4</th>"
    body = []
    for rate, label, better in table_rows(rates, vals):
        row, scene = [], {}
        for tag, _ in TAGS:
            if tag in vals:
                v, sc = vals[tag]
                scene.update(sc)
                unparsed = len(cells[(set_, tag)]) - len(v.get(rate, {})) if rate in PARSED_ONLY else None
                row.append(_cell(rate_ci(v.get(rate, {}), sc), rate, unparsed))
            else:
                row.append('<td class="num small">not run yet</td>')
        g = {t: vals[t][0].get(rate) for t in vals}
        row += [_diff_cell(g.get("d4"), g.get(o), scene, rate, better) for o in ("d3", "r4")]
        label += " (parsed only)" if rate in PARSED_ONLY else ""
        body.append(f"<tr><th>{html.escape(label)}</th>{''.join(row)}</tr>")
    return (f'<section><h2>{html.escape(title)}</h2><div class="table-scroll"><table><thead><tr><th></th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>{{samples}}</section>')


def _panel(image_path, gt, pred, color, size=300):
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    d = ImageDraw.Draw(img)
    if gt:
        draw_polyline(d, [(p[0], p[1]) for p in gt], GT_GREY, W, H, width=9)
    if pred:
        draw_path(d, pred, color, W, H)
    img.thumbnail((size, size), Image.LANCZOS)
    return img


def _picks(keys):
    keys = sorted(keys)
    step = max(len(keys) // N_SAMPLES, 1)
    return keys[::step][:N_SAMPLES]


def sample_cards(set_, cells, data_dir):
    """12 sample predictions: both texts of a pair side by side (pairs), d4 vs d3 (no-text)."""
    if (set_, "d4") not in cells:
        return ""
    data_file = Path(data_dir) / f"{set_}.json"
    imgs = ({r["id"]: r["image"][0] for r in json.loads(data_file.read_text())} if data_file.exists() else {})
    rows = {r["id"]: r for r in cells[(set_, "d4")]}
    other = {r["id"]: r for r in cells.get((set_, "d3"), [])}

    def card(title, ids, panels, lines):
        img = ""
        if all(i in imgs and Path(imgs[i]).exists() for i in ids):
            img = f'<img src="{embed_jpeg(side_by_side(*panels), 640, 82)}" alt="{html.escape(title)}" loading="lazy">'
        return (f'<figure class="pair">{img}<figcaption><span class="pid">{html.escape(title)}</span>'
                f'<ul class="instr-list">{"".join(lines)}</ul></figcaption></figure>')

    cards = []
    if set_ == "eval_d4_pairs":
        pairs = {}
        for r in rows.values():
            pairs.setdefault(r["habitat_meta"].get("pair_id"), []).append(r)
        pairs = {k: sorted(v, key=lambda r: r["habitat_meta"].get("side") or "") for k, v in pairs.items() if k and len(v) == 2}
        for k in _picks(pairs):
            a, b = pairs[k]
            lines, panels = [], []
            for r in (a, b):
                p, g, alt = _route(r)
                ok = bool(p) and instruction_follow(p, g, alt)["follows"]
                lines.append(f'<li><span class="instr">“{html.escape(str(r["habitat_meta"].get("instruction")))}” '
                             f'({html.escape(str(r["habitat_meta"].get("side")))}) '
                             f'<span class="outcome {"ok" if ok else "miss"}">{"followed" if ok else "not followed"}</span></span></li>')
                if r["id"] in imgs and Path(imgs[r["id"]]).exists():
                    panels.append(_panel(imgs[r["id"]], g, p, COLORS["d4"]))
            cards.append(card(f"d4 · {k}", [a["id"], b["id"]], panels, lines))
    else:
        for k in _picks(rows):
            r = rows[k]
            tie = " (tie)" if r["habitat_meta"].get("tie") else ""
            lines, panels = [], []
            for tag, rr in (("d4", r), ("d3", other.get(k))):
                if rr is None:
                    continue
                p, g, alt = _route(rr)
                ok = bool(p) and instruction_follow(p, g, alt)["follows"]
                thr = bool(p) and through_obstacle(p, g, alt)
                lines.append(f'<li><span class="instr">{tag}: <span class="outcome {"ok" if ok else "miss"}">'
                             f'{"shorter route" if ok else "longer route / unparsed"}</span>{", through the obstacle" if thr else ""}{tie}</span></li>')
                if k in imgs and Path(imgs[k]).exists():
                    panels.append(_panel(imgs[k], g, p, COLORS[tag]))
            cards.append(card(f"{k}", [k], panels, lines))
    return f'<h3>Samples</h3><div class="gallery">{"".join(cards)}</div>' if cards else ""


EXTRA_CSS = ".instr-list li{display:block}.ok{color:var(--ok)}.miss{color:var(--miss)}.pair img{aspect-ratio:auto}.gallery{grid-template-columns:repeat(auto-fill,minmax(340px,1fr))}"


def build_page(eval_dir, data_dir):
    cells = load_cells(eval_dir)
    sections = "".join(set_table(s, cells).replace("{samples}", sample_cards(s, cells, data_dir)
                                                   if s in ("eval_d4_pairs", "eval_d4_notext_twoway") else "")
                       for s in SETS)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>D4 Eval Report</title>
<meta name="claude:search" content="An evaluation report comparing three path-prediction models on two-way frames and goal-only frames. Tables of rates with confidence intervals and paired differences, followed by sample frames with predicted and described routes drawn on them. A model benchmark or results page.">
<style>{v1.CSS}{EXTRA_CSS}</style></head><body><div class="wrap">
<header><span class="eyebrow">d4 · goal always given, description optional</span><h1>D4 Eval Report</h1>
<p class="lede">d4, d3 and round 4 on four eval sets. Every rate carries a scene-clustered 95% bootstrap interval;
differences are paired on the same pair or record, resampling scenes. A difference is green (better) or red (worse) when its interval excludes zero.</p>
<p class="note">Success proposal: d4's pair success above d3's and round 4's (interval excludes zero); on the d3 sets d4 within
the interval of d3 (text form) and of round 4 (goal-only form). On the text sets round 4 is the text-blind reference.</p>
<p class="note">d4 vs d3 also differs in batch layout (spec decision 7: d4 trains at batch 2 × grad-accum 8 on a 3g.40gb slice,
d3 trained at 1 × 16 on a 1g slice), so a gap is not purely the data. Scores are on the raw model output. Rates marked
"parsed only" leave unparsed predictions out (each cell says how many), so their d4 − d3 / d4 − round 4 differences
run over the predictions both models parsed; every other rate counts an unparsed prediction as a miss.</p></header>
{sections}
<section><h3>Regenerate</h3><pre>uv run scripts/visualize_d4.py</pre></section>
</div></body></html>"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "outputs" / "eval_d4")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "d4_report.html")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "prepared_habitat_d4")
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_page(args.eval_dir, args.data_dir))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
