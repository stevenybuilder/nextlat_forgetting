# Which paths does NextLat forget?

Change two edges in a graph and the correct path from node 65 to node 10 switches from `65 → 11 → 85 → 16 → 10` to `65 → 4 → 19 → 16 → 10`. Can a transformer learn the new route and still solve the original graph?

[Open in Colab](https://colab.research.google.com/github/stevenybuilder/nextlat_forgetting/blob/main/continual/retention.ipynb) · [Results and controls](continual/README.md) · [Training code](continual/run.py) · [Scores](continual/results/summary.csv)

## What changed with replay?

I fine-tuned three small [NextLat](https://github.com/JaydenTeoh/NextLat) models on 256 modified graphs. Each replay update mixed 96 new examples with 32 old ones. The old examples were either the original versions of those graphs or unrelated graphs. Success required all five nodes to be correct on **both** versions.

| Examples replayed | Old routes | New routes | Both in a pair |
| --- | ---: | ---: | ---: |
| No replay | 0.3% | 100.0% | 0.3% |
| Unrelated old routes | 0.5% | 100.0% | 0.5% |
| Matched old routes | 96.1% | 99.3% | 95.4% |

The scores average three seeds on synthetic training examples. Replay protected the routes it rehearsed. The [larger experiment](continual/README.md#full-graph-banks) tests 2,000 old paths against four banks of 5,000 new graphs. Under conflict, the model struggled to learn the larger banks within 250 updates.

## Earlier studies

- [Path-Star training dynamics](docs/BASIN_CASE_STUDY.md) · Two selected 12-layer runs diverged at the first branch, solving 99.96% and 18.26% of 20,000 held-out graphs.
- [Robot planning](intended_futures/RESULTS.md) · Tests of whether a robot policy represents its intended target and whether an intervention changes its actions.

[Research index](docs/INDEX.md) · [Earlier overview](https://github.com/stevenybuilder/nextlat_forgetting/tree/058faced6cbfcf510d1ead2b2103b122b8716f80)
