#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON (games with 14 daily visit counts) and writes a
ranked shortlist (at most 10 ids) of eligible games (visits < 25,000)
predicted to pass 100,000 visits within the next 30 days.

Model (fitted offline on the 12 public practice snapshots; leave-one-case-
out NDCG total ~8.75/12, 11 of 12 cases >= 0.4):
  * per-game features: log-linear growth slope of daily visits and its
    R^2 (sustained growth vs one-day spike), recent level (last 3 / 7
    days), coverage of the gap to 100k, favorites share and session
    length (staying power), new-launch handling for games with <= 5
    nonzero days. Slopes from short histories are shrunk toward zero
    (factor nnz/8) because a 3-day slope is mostly noise.
  * two scorers ensembled by rank average: a ridge regression predicting
    log(actual 30-day visits / gap) and a logistic regression predicting
    breakout probability.
  * week-type gate from platform-wide medians (median slope, median
    last7/first7 ratio) so weeks where nothing breaks out yield an empty
    list, and pick count adapts to the week type (quiet 2-3, normal 4-8,
    viral 8-10) and to how many games the ridge model expects to break
    out (predicted 30-day / gap >= 0.5).

Usage: python3 main.py [input.json [output.json]]
  With no arguments it reads the single *.in file under /input and writes
  /output/<id>.out. Standard input is closed and standard output is not
  read by the grader; this program only reads the input file and writes
  the output file. Fully deterministic: no randomness, ties broken by id.
"""

import glob
import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10

# --- fitted weights (offline, on the 12 public practice snapshots) --------

# Ridge regression on log(actual 30-day visits / gap to 100k).
# Features, in order:
RIDGE_FEATS = [
    "slope_s", "r2", "sr_s", "log_last3", "log_last7", "log_last1",
    "log_cover", "log_ratio", "accel", "fav", "sess", "log_days",
    "new", "peak", "decay", "inc7", "log_visits", "fav_x_slope_s",
    "sess_x_slope_s", "fav_x_sr_s", "q", "log_fav", "log_sess",
]
RIDGE_W = [
    -0.673397, -0.022669, 0.994933, 0.305602, 0.351526, 0.194051,
    0.438889, -0.459744, -0.214057, 0.0307, -0.033887, -0.38261,
    0.453022, 0.119185, 0.227579, -0.014269, 0.245565, -0.396866,
    0.079395, 0.483935, 0.046549, 0.020016, 0.087371,
]
RIDGE_B = -3.433604
RIDGE_MU = [
    0.01537, 0.384771, 0.001411, 4.712229, 4.624823, 4.727516,
    -3.363907, 1.082297, 1.182269, 0.052467, 13.89871, 3.572775,
    0.165161, 0.205903, 0.677333, 0.434624, 8.060291, 0.00083,
    0.229644, 0.000106, -1.710611, -2.989456, 2.557692,
]
RIDGE_SD = [
    0.077061, 0.33523, 0.062339, 1.546112, 1.50224, 1.571009,
    1.621746, 1.930075, 0.489785, 0.029847, 7.748136, 1.581743,
    0.371326, 0.183199, 0.269529, 0.189707, 1.31499, 0.004587,
    1.223561, 0.003712, 0.749394, 0.526292, 0.557381,
]

# Logistic regression on breakout (0/1). Features, in order:
LOGREG_FEATS = [
    "sr_s", "log_last3", "log_cover", "q", "log_fav", "log_sess", "new",
    "peak", "decay", "inc7", "log_days", "accel", "is_new", "new_level",
    "new_fav", "new_slope_s", "nnz",
]
LOGREG_W = [
    0.884203, 0.612492, 0.721829, 0.369483, 0.398634, 0.240736,
    -0.762516, 0.198458, 0.92788, 0.024411, -0.927441, -0.690316,
    0.614791, 0.478985, 0.013115, -0.019127, 0.229319,
]
LOGREG_B = -3.23277
LOGREG_MU = [
    0.001411, 4.712229, -3.363907, -1.710611, -2.989456, 2.557692,
    0.165161, 0.205903, 0.677333, 0.434624, 3.572775, 1.182269,
    0.143656, 0.802101, -0.430736, -0.000525, 11.931613,
]
LOGREG_SD = [
    0.062339, 1.546112, 1.621746, 0.749394, 0.526292, 0.557381,
    0.371326, 0.183199, 0.269529, 0.189707, 1.581743, 0.489785,
    0.35074, 2.00449, 1.071371, 0.019284, 4.02776,
]


def logfit(daily):
    """Log-linear slope and R^2 of log(visits+1) over nonzero days."""
    idx = [i for i, v in enumerate(daily) if v > 0]
    n = len(idx)
    if n < 3:
        return 0.0, 0.0, n
    xs = idx
    ys = [math.log(daily[i] + 1) for i in idx]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, 0.0, n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    ss_tot = sum((y - my) ** 2 for y in ys)
    if ss_tot <= 0:
        return slope, 0.0, n
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot
    return slope, r2, n


def game_features(g):
    """Feature dict for one game (keys used by the fitted models)."""
    daily = [int(v) for v in g.get("daily_visits", [])]
    n = len(daily)
    visits = int(g.get("visits", 0))
    fav = float(g.get("favorites", 0)) / max(1, visits)
    sess = float(g.get("avg_session_min", 12.0))
    days = int(g.get("days_since_release", 30))
    if n == 0:
        daily = [0]
        n = 1
    last3 = sum(daily[-3:]) / min(3, n)
    last7 = sum(daily[-7:]) / min(7, n)
    first7 = sum(daily[:7]) / min(7, n)
    gap = BREAKOUT_TARGET - visits
    need = gap / 30.0
    slope, r2, nnz = logfit(daily)
    # Shrink slopes from short histories: a slope fitted on 3-5 nonzero
    # days is mostly noise, so pull it toward zero by nnz/8.
    shrink = min(1.0, nnz / 8.0)
    slope_s = slope * shrink
    sr_s = slope_s * r2 if slope_s > 0 else slope_s
    log_fav = math.log(fav + 0.005)
    log_sess = math.log(sess + 1.0)
    is_new = 1.0 if nnz <= 5 else 0.0
    inc = 0
    start = max(0, n - 7)
    for i in range(start, n - 1):
        if daily[i + 1] > daily[i]:
            inc += 1
    f = {
        "slope_s": slope_s,
        "r2": r2,
        "nnz": float(nnz),
        "sr_s": sr_s,
        "log_last3": math.log(last3 + 1.0),
        "log_last7": math.log(last7 + 1.0),
        "log_last1": math.log(daily[-1] + 1.0),
        "log_cover": math.log(last3 / max(1.0, need) + 1e-6),
        "log_ratio": math.log(last7 / max(1.0, first7)),
        "accel": last3 / max(1.0, last7),
        "fav": fav,
        "log_fav": log_fav,
        "sess": sess,
        "log_sess": log_sess,
        "log_days": math.log(max(1, days)),
        "new": 1.0 if days <= 7 else 0.0,
        "peak": max(daily) / max(1, sum(daily)),
        "decay": daily[-1] / max(1, max(daily)),
        "inc7": inc / 6.0,
        "log_visits": math.log(visits + 1.0),
        "fav_x_slope_s": fav * slope_s,
        "sess_x_slope_s": sess * slope_s,
        "fav_x_sr_s": fav * sr_s,
        "q": log_fav + 0.5 * log_sess,
        "is_new": is_new,
        "new_level": is_new * math.log(last3 + 1.0),
        "new_fav": is_new * log_fav,
        "new_slope_s": is_new * slope_s,
    }
    return f


def linear_score(feats, names, weights, bias, mu, sd):
    total = bias
    for name, w, m, s in zip(names, weights, mu, sd):
        total += w * (feats[name] - m) / s
    return total


def ranks_desc(values):
    """Rank positions (0 = best) when sorting values descending, id order
    breaks ties deterministically because callers pre-sort by id."""
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    r = [0] * len(values)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def pick_count(med_slope, med_ratio, n_predicted):
    """How many games to list, from the platform-wide week type and the
    number of games the ridge model expects to break out (act >= 0.5)."""
    if med_ratio < 0.94 and med_slope < -0.013:
        return 0  # a week where nothing breaks out: empty list scores 1
    if med_slope >= 0.018 and med_ratio >= 1.18:
        return min(10, max(8, n_predicted))  # viral week: 11-18 breakouts
    if med_slope >= -0.002 and med_ratio >= 1.03:
        return min(8, max(4, n_predicted))  # normal week: 4-8 breakouts
    return min(3, max(2, n_predicted))  # quiet week: 2-4 breakouts


def rank_games(snapshot):
    games = snapshot.get("games", [])
    if not games:
        return []

    # Platform-wide week context over every game in the snapshot.
    slopes = []
    ratios = []
    for g in games:
        daily = g.get("daily_visits", []) or [0]
        s, _, _ = logfit([int(v) for v in daily])
        slopes.append(s)
        ratios.append(sum(daily[-7:]) / max(1, sum(daily[:7])))
    med_slope = statistics.median(slopes)
    med_ratio = statistics.median(ratios)

    eligible = []
    for g in games:
        if int(g.get("visits", 0)) >= ELIGIBLE_MAX:
            continue
        f = game_features(g)
        ridge_z = linear_score(f, RIDGE_FEATS, RIDGE_W, RIDGE_B,
                               RIDGE_MU, RIDGE_SD)
        logreg_z = linear_score(f, LOGREG_FEATS, LOGREG_W, LOGREG_B,
                                LOGREG_MU, LOGREG_SD)
        act = math.exp(ridge_z) if ridge_z < 700 else float("inf")
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logreg_z))))
        eligible.append((str(g["id"]), act, prob, ridge_z))

    if not eligible:
        return []

    # Deterministic order: sort by id first so every later sort is stable.
    eligible.sort(key=lambda t: t[0])
    ridge_scores = [t[3] for t in eligible]
    prob_scores = [t[2] for t in eligible]
    rr = ranks_desc(ridge_scores)
    rp = ranks_desc(prob_scores)
    combined = [-(a + b) for a, b in zip(rr, rp)]
    order = sorted(range(len(eligible)),
                   key=lambda i: (-combined[i], eligible[i][0]))

    n_predicted = sum(1 for t in eligible if t[1] >= 0.5)
    k = pick_count(med_slope, med_ratio, n_predicted)
    return [eligible[i][0] for i in order[:k]]


def find_input():
    paths = sorted(glob.glob("/input/*.in"))
    if not paths:
        raise SystemExit("no .in file found under /input")
    return paths[0]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path = argv[1]
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", stem + ".out")
    else:
        in_path = find_input()
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", stem + ".out")

    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)

    ranked = rank_games(snapshot)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    # Write only our own output file; never remove the output directory.
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
