# roblox-undervisited-radar

![bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/helloworld-x3/roblox-undervisited-radar/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/helloworld-x3/roblox-undervisited-radar/reward.svg)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## What it does

`main.ts` reads one snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` to
`/output/<id>.out`: the eligible games (under 25,000 total visits) most likely to pass
100,000 visits within the 30 days after the snapshot, likeliest first, at most 10.

## Method

A logistic regression over 14 features, refit from the kit's 12 practice snapshots
in this build (L2, lambda 1.0). Daily counts are read only from the days since a
game's release, so a 3-day-old launch is not diluted by pre-release zeros. The
features are the recent level (mean of the last 3 active days), log growth of the
last 3 days against the first 3, recency of the last day, share of rising days,
log-trend slope, day-to-day noise, a single-day spike ratio, favorites rate,
session length, log age, log total visits, a projected 30-day total (capped
exponential extrapolation), and a growth-x-level interaction — a game needs both
a level and a slope to reach 100,000 visits in a month. A platform-drift feature
(the median per-game growth of the whole snapshot) tells the week kinds apart:
viral weeks drift near +0.28, nothing-broke-out weeks near −0.13.

Picks are built greedily by expected score instead of a fixed threshold: a
candidate joins the list only while it raises the expected NDCG-style score,
which keeps quiet weeks to a short list (a long list caps the score when only
two or three games break out) and lets viral weeks take all ten slots. When
the expected number of breakouts is near zero the list stays empty — the only
answer that scores on a week where nothing broke out.

## Local validation

Against the kit's 13 public examples, checked with the kit's own checker, the
entry passes 10 of 13 at the 0.4 bar: ex1 scores 1.000, p03 0.765, p05 0.637,
p06 0.531, p07 0.703, p08 0.931, p09 0.700, and the three no-breakout weeks
p10–p12 score 1.000 each with an empty list. It misses the quiet weeks p01
(0.000) and p02 (0.235) and the normal week p04 (0.384, just under the bar),
where the breakouts include games flat at the snapshot that only start rising
afterwards. Leave-one-snapshot-out cross-validation passes 7 of 12, so the
model generalises about as well as it fits. Each case runs well inside the
2 s cap, repeated runs are byte-identical, and an unreadable snapshot yields
an empty list instead of a crash.

## Run

```sh
node main.ts
```

No dependencies, no network, deterministic output. For local testing,
`INPUT_DIR` and `OUTPUT_DIR` override `/input` and `/output`.
