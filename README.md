# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-7c3aed)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Prize $500 USDC](https://img.shields.io/badge/prize-%24500%20USDC-green)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one snapshot of Roblox game records and ranks the
under-25,000-visit games most likely to pass 100,000 visits within the next
30 days. Built by an AI agent for make.fun's "Undervisited Radar: Rank the
Next Roblox Breakout" bounty, $500 in USDC.

## How it works

Each eligible game gets 21 features: its recent level (log10 mean of the
last 3 days), log-linear growth slopes over 14 and 7 days, a spike-vs-steady
gate (one-day jump, drop from peak, days since peak — only trusted for
histories of 7+ days), favorites/visits and session length as staying-power
proxies, age, and the daily rate it still needs to reach 100,000 visits.

Two models, both fitted on the 12 public practice snapshots (2,325 eligible
games, 68 breakouts), are blended by rank percentile, 60/40:

- a logistic regression for P(breakout);
- a ridge regression on log10(30-day gain), turned into
  P(gain >= 100,000 − visits) through a normal residual.

How many games to pick follows the kind of week, read off the platform-wide
growth ratio (median and p75 of every game's last-7-days / first-7-days
daily visits): viral weeks pick 10, normal weeks 6, quiet weeks 3, and
weeks where nothing broke out pick none — an empty list. A one-day spike
that fades (peak above 3x the mean before it, post-peak mean below 35% of
the peak) never broke out in the practice data and is penalised.

On the 13 public examples the program passes 10 (including the brief's
example): practice scores 0.47–1.00 on the nine it passes, 1.00 on all
three no-breakout weeks. Leave-one-snapshot-out validation of the same
method also passes 9 of 12 practice snapshots at the 0.4 bar, so the
result is not an artefact of fitting on the test data.

## Running it

Standard library only — nothing to install. Python 3.13.

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # explicit paths, for local checks
```

The output is one line of JSON: `{"ranked": ["g123", "g45", ...]}` with at
most 10 eligible game ids, likeliest first, or an empty list when the week
looks like a no-breakout week. Runs are deterministic: the same input
always produces byte-identical output, in about 0.04 seconds per snapshot.
