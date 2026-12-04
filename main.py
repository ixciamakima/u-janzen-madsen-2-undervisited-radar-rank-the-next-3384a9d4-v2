"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes a ranked shortlist
of at most 10 eligible game ids to /output/<id>.out.

Method (fitted on the 12 public practice snapshots, 2325 eligible games,
68 breakouts): 21 features per game feed two models whose rank percentiles
are blended 60/40 -- a logistic regression for P(breakout) and a ridge
regression on log10(30-day gain) turned into P(gain >= 100000 - visits)
through a normal residual. How many games to pick follows the kind of week,
detected from the platform-wide growth ratio (median and p75 of each game's
last-7-days / first-7-days daily visits): viral -> 10, normal -> 6,
quiet -> 3, no-breakout -> empty list. A one-day spike that fades (peak
above 3x the mean before it, post-peak mean below 35% of the peak) never
broke out in the practice data, so it enters as a penalty feature.
Snapshots too small to read the week type from (fewer than 10 usable
growth ratios, e.g. the brief's 2-game example) fall back to the 6
highest-ranked eligible games.

Standard library only, deterministic: ties break by game id.
"""

import json
import math
import os
import sys

# Fitted weights (logistic regression, standardized features).
W_LOG = [0.698587, 0.239642, -0.11581, -0.009948, 0.51618, 0.908084,
         -0.350697, 0.291737, -0.456366, 0.359805, 0.212757, -0.309002,
         0.404008, 0.665777, 0.159601, 0.240332, 0.051758, 0.481422,
         -0.146322, -0.509453, -0.08798]
B_LOG = -4.90482

# Fitted weights (ridge on log10 30-day gain, standardized features).
W_RIDGE = [0.336097, 0.080457, -0.167488, -0.037419, 0.092265, 0.215546,
           -0.067083, -0.04454, -0.127694, 0.025431, 0.028849, -0.10612,
           0.045098, 0.327066, 0.029573, -0.066617, 0.202635, 0.163519,
           -0.088149, -0.072202, 0.027537]
RIDGE_MEAN = 3.477918
RIDGE_SIGMA = 0.311491

# Standardization constants from the practice data.
MU = [2.046495, 0.053647, 0.077803, 0.469517, 0.44691, 0.677333, 0.420215,
      0.842581, 0.271134, 0.052467, 13.89871, 1.551636, 3.494379, -1.447885,
      3.50054, 0.640781, 0.451463, 0.852258, 1.369391, 0.256344, 0.056774]
SD = [0.671468, 0.088735, 0.180119, 0.838766, 0.458811, 0.269529, 0.362476,
      0.364196, 0.285842, 0.029847, 7.748136, 0.686942, 0.031031, 0.685728,
      0.571093, 1.051828, 0.782064, 0.287697, 1.192285, 0.436614, 0.231411]

PICKS = {"none": 0, "quiet": 3, "normal": 6, "viral": 10}


def _slope(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(vals) / n
    den = sum((j - mean_x) ** 2 for j in range(n))
    if den == 0:
        return 0.0
    return sum((j - mean_x) * (y - mean_y) for j, y in enumerate(vals)) / den


def features(game):
    d = game["daily_visits"]
    n = len(d)
    lv = [math.log10(x + 1) for x in d]
    last3 = d[-3:]
    first3 = d[:3]
    mean3 = sum(last3) / len(last3)
    mean7_last = sum(d[-7:]) / len(d[-7:])
    mean7_first = sum(d[:7]) / len(d[:7])
    peak = max(d)
    peak_idx = d.index(peak)
    others = d[:peak_idx] + d[peak_idx + 1:]
    mean_others = sum(others) / len(others) if others else 0.0
    nz = sum(1 for x in d if x > 0)
    before = d[:peak_idx]
    after = d[peak_idx + 1:]
    mean_before = sum(before) / len(before) if before else 0.0
    mean_after = sum(after) / len(after) if after else 0.0
    fade = 1.0 if (peak_idx < n - 1 and peak > 3 * max(mean_before, 1)
                   and mean_after < 0.35 * peak) else 0.0
    visits = game["visits"]
    need = (100000 - visits) / 30.0
    mean_lv = sum(lv) / n if n else 0.0
    if n > 1:
        var = sum((y - mean_lv) ** 2 for y in lv) / n
        vol = math.sqrt(var) / (mean_lv + 1e-9)
    else:
        vol = 0.0
    spike = math.log10(peak / max(mean_others, 1) + 1e-9) if mean_others > 0 \
        else math.log10(peak + 1)
    gate = 1.0 if nz >= 7 else 0.0
    fav = game.get("favorites", 0)
    f = [
        math.log10(mean3 + 1),                                  # 0 lvl3
        _slope(lv),                                              # 1 slope14
        _slope(lv[-7:]),                                         # 2 slope7
        math.log10(mean7_last + 1) - math.log10(mean7_first + 1),  # 3 grow7
        spike,                                                   # 4 spike
        d[-1] / peak if peak > 0 else 0.0,                       # 5 last/max
        (n - 1 - peak_idx) / max(n - 1, 1),                      # 6 days since peak
        gate,                                                    # 7 hist gate
        spike * gate,                                            # 8 spike gated
        fav / visits if visits > 0 else 0.0,                     # 9 fav ratio
        game.get("avg_session_min", 0.0),                        # 10 session
        math.log10(max(game.get("days_since_release", 1), 1)),   # 11 log age
        math.log10(need + 1),                                    # 12 need rate
        math.log10(mean3 + 1) - math.log10(need + 1),            # 13 cover
        math.log10(visits + 1),                                  # 14 log visits
        math.log10(mean3 + 1) - math.log10(sum(first3) / 3 + 1),  # 15 short grow
        vol,                                                     # 16 vol
        nz / n if n else 0.0,                                    # 17 nonzero frac
        d[-1] / mean7_last if mean7_last > 0 else 0.0,           # 18 last/mean7
        1.0 if game.get("days_since_release", 99) < 14 else 0.0,  # 19 young
        fade,                                                    # 20 fade
    ]
    return f


def week_type(games):
    ratios = []
    for g in games:
        d = g["daily_visits"]
        first = sum(d[:7])
        last = sum(d[7:])
        if first > 0 and len(d) >= 14:
            ratios.append(last / first)
    if len(ratios) < 10:
        return "small"
    ratios.sort()
    med = ratios[len(ratios) // 2] if len(ratios) % 2 == 1 else \
        (ratios[len(ratios) // 2 - 1] + ratios[len(ratios) // 2]) / 2.0
    p75 = ratios[int(0.75 * len(ratios))]
    if med <= 0.92 and p75 <= 1.12:
        return "none"
    if med <= 1.00:
        return "quiet"
    if med <= 1.12:
        return "normal"
    return "viral"


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _percentile(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    denom = max(len(values) - 1, 1)
    for rank, idx in enumerate(order):
        ranks[idx] = rank / denom
    return ranks


def rank_games(games):
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    probs_log = []
    probs_ridge = []
    for g in eligible:
        f = features(g)
        fs = [(v - MU[j]) / SD[j] for j, v in enumerate(f)]
        z = B_LOG + sum(w * x for w, x in zip(W_LOG, fs))
        z = max(-30.0, min(30.0, z))
        probs_log.append(1.0 / (1.0 + math.exp(-z)))
        pred = RIDGE_MEAN + sum(w * x for w, x in zip(W_RIDGE, fs))
        need = 100000 - g["visits"]
        probs_ridge.append(1.0 - _norm_cdf(
            (math.log10(need) - pred) / RIDGE_SIGMA))
    r1 = _percentile(probs_log)
    r2 = _percentile(probs_ridge)
    scored = [(0.6 * a + 0.4 * b, g["id"])
              for a, b, g in zip(r1, r2, eligible)]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored]


def main():
    if len(sys.argv) > 1:
        in_path = sys.argv[1]
        case_id = os.path.splitext(os.path.basename(in_path))[0]
        out_path = sys.argv[2] if len(sys.argv) > 2 else \
            os.path.join("/output", case_id + ".out")
    else:
        names = sorted(n for n in os.listdir("/input")
                       if n.endswith(".in"))
        if not names:
            os.makedirs("/output", exist_ok=True)
            with open("/output/empty.out", "w", encoding="utf-8") as fh:
                fh.write('{"ranked": []}\n')
            return
        case_id = os.path.splitext(names[0])[0]
        in_path = os.path.join("/input", names[0])
        out_path = os.path.join("/output", case_id + ".out")
    with open(in_path, encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap["games"]
    kind = week_type(games)
    if kind == "small":
        count = min(6, len([g for g in games if g["visits"] < 25000]))
    else:
        count = PICKS[kind]
    ranked = rank_games(games)[:count]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
