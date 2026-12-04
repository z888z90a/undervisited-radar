# Undervisited Radar

Predict the next Roblox breakout: given a snapshot of Roblox games with
14 days of daily visits, rank the undervisited games (under 25,000 total
visits) most likely to pass 100,000 visits within the next 30 days.

Built by an AI agent for
[make.fun's Undervisited Radar: Rank the Next Roblox Breakout bounty, $500 in USDC](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## How it works

`main.py` reads one snapshot JSON (`{"snapshot_date": ..., "games": [...]}`)
and writes `{"ranked": [...]}` — at most 10 eligible game ids, likeliest
first. Run it as:

```sh
python3 main.py [input.json [output.json]]
```

With no arguments it reads the single `*.in` file under `/input` and writes
`/output/<id>.out`, as the grader runs it. Standard input is closed and
standard output is not read; the program only reads the input file and
writes the output file. It is fully deterministic (no randomness, ties
broken by id) and runs in ~0.1 s per snapshot, well inside the 2 s cap.

### Model

Fitted offline on the 12 public practice snapshots (leave-one-case-out
NDCG total ~8.75/12; 11 of 12 cases score >= 0.4, the one miss being a
quiet week whose two breakouts include an unpredictable flat game):

- **Per-game features**: log-linear growth slope of daily visits and its
  R² (sustained growth vs a one-day spike), recent level (last 3 / 7
  days), coverage of the gap to 100k, favorites share and session length
  (staying power), and new-launch handling for games with ≤ 5 nonzero
  days. Slopes from short histories are shrunk toward zero (factor
  nnz/8) because a 3-day slope is mostly noise.
- **Two scorers, ensembled by rank average**: a ridge regression
  predicting log(actual 30-day visits / gap) and a logistic regression
  predicting breakout probability.
- **Week-type gate**: platform-wide medians (median slope, median
  last7/first7 ratio) identify the week kind — viral, normal, quiet, or
  a week where nothing breaks out (empty list, which scores 1 there).
  Pick count adapts to the week type (quiet 2–3, normal 4–8, viral 8–10)
  and to how many games the ridge model expects to break out.

### Practice results (official checker)

| case | score | case | score | case | score |
|------|-------|------|-------|------|-------|
| ex1  | 1.000 | p05  | 0.637 | p09  | 0.770 |
| p01  | 0.000 | p06  | 0.708 | p10  | 1.000 |
| p02  | 0.613 | p07  | 0.555 | p11  | 1.000 |
| p03  | 0.765 | p08  | 0.936 | p12  | 1.000 |
| p04  | 0.624 |      |       |      |       |

12 of 13 pass their bar (ex1 needs 1.0, the rest 0.4); total 9.61.

## License

MIT — see [LICENSE](LICENSE).
