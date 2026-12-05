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

A logistic model fitted on the 12 public practice snapshots scores each game from
spike-robust features of its 14 daily visit counts — median level of the last 7 days,
median log day-over-day change, share of rising days, and the noise of the daily
changes — plus its favorites share, session length, age, and total visits. A single-day
spike barely moves a median, while steady day-after-day growth lifts every one of these
features, which is what separates a game that keeps growing from one whose spike fades
within days. Three snapshot-level features (median growth across all games, share of
games that both grow fast and rise steadily, share of fast growers) shift the model per
week: in a week where nothing is going to break out the whole platform is weak, so when
almost no game grows fast and steadily the program answers with an empty list — the only
answer that scores on such a week. Picks are the games whose modelled breakout
probability is at least 0.15, best first, at most 10.

## Local validation

Against the kit's 13 public examples (checked with the kit's own checker), the entry
passes 10 of 13 at the 0.4 bar: ex1 scores 1.000, p03 0.765, p04 0.412, p05 0.427,
p07 0.543, p08 0.791, p09 0.693, and the three no-breakout weeks p10–p12 score 1.000
each with an empty list. It misses the quiet weeks p01 (0.000) and p02 (0.235) and
p06 (0.385), where the breakouts include new launches and games that are flat at the
snapshot and only start rising afterwards. Each case runs in about 0.18 s, well inside
the 2 s cap, and repeated runs are byte-identical; malformed input yields an empty
list instead of a crash.

The weights were refitted on 2026-12-05 with a much weaker L2 penalty (lambda = 1e-4),
chosen by leave-one-snapshot-out cross-validation on the 12 practice snapshots; the
previous fit passed 9 of 13 (p05 failed at 0.275) and no previously passing case drops
below its bar after the refit. A candidate change to the features themselves (medians
over post-release days only) was tried and rejected: it scored worse than the refit
alone, so the feature definitions are unchanged.

## Run

```sh
node main.ts
```

No dependencies, no network, deterministic output. For local testing,
`INPUT_DIR` and `OUTPUT_DIR` override `/input` and `/output`.
