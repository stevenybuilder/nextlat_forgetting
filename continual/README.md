# Sequential fine-tuning on Path-Star graphs

The model first memorizes paths on 4,000 graphs. Half have matching examples in the next task. The other 2,000 measure how much unrelated knowledge is lost. Each path has five nodes, all of which must be correct.

[Colab notebook](retention.ipynb) · [Protocol](PROTOCOL.md) · [Follow-up design](SUBSET.md) · [Per-seed results](results/summary.csv)

## Full graph banks

Every row starts from the same saved weights within a seed. The original task and each of four new graph banks share no identical graph. The start and goal are held fixed for each matched pair. The rows below show means over seeds 41, 42 and 43 after 250 updates.

| Fine-tuning condition | Forgotten | Old exact | New exact | Unpaired controls |
| --- | ---: | ---: | ---: | ---: |
| 18 shared edges, same route | 1.2% | 98.8% | 98.2% | 69.2% |
| 18 shared edges, changed route | 99.3% | 0.7% | 3.6% | 0.8% |
| 8 shared edges, same route | 1.4% | 98.6% | 97.4% | 49.5% |
| 8 shared edges, changed route | 97.1% | 2.9% | 7.6% | 1.9% |
| 18, changed + unrelated replay | 96.0% | 4.0% | 14.0% | 72.2% |
| 18, changed + paired replay | 67.0% | 33.0% | 7.9% | 12.1% |

**Forgotten** counts originally correct paired paths that became incorrect, divided by the originally correct count. The other columns use all 2,000 old paths, 5,000 new paths and 2,000 controls respectively. Replay rows add 32 old examples per step. Plain fine-tuning uses 96 new examples.

Changing the answer increased forgetting by 98.1 percentage points with 18 shared edges and 95.6 points with eight. The difference between these penalties was +2.5 points. Both conflict conditions also showed low new-route accuracy. This makes it hard to separate selective forgetting from a broader loss of performance.

## Matched replay on 256 route pairs

I reduced the new task to the first 256 distinct paired examples in the high-overlap conflict stream. This follow-up tests whether the model can learn both mappings. It reuses the full study's three saved starting models. The two replay conditions have the same number of gradient updates and identical new examples.

| Examples replayed | Old routes | New routes | Both in a pair |
| --- | ---: | ---: | ---: |
| No replay | 0.3% | 100.0% | 0.3% |
| Unrelated old routes | 0.5% | 100.0% | 0.5% |
| Matched old routes | 96.1% | 99.3% | 95.4% |

| Seed | Both, no replay | Both, unrelated replay | Both, matched replay |
| --- | ---: | ---: | ---: |
| 41 | 1 | 3 | 235 |
| 42 | 0 | 0 | 248 |
| 43 | 1 | 1 | 250 |

Each count is out of 256 pairs. The tradeoff also ran in the other direction. Matched replay preserved 14.2% of the 256 unrelated control routes, compared with 99.7% when those controls were rehearsed. This experiment uses known pair identities to select replay examples. It leaves open how to choose examples automatically or generalize to unseen graphs.

## Initial learning check

Two seeds fell below the 90% learning threshold in the initial 2,000-update run. I kept those results and repeated all three seeds with an extended schedule. The table reports counts for paired / unpaired paths, each out of 2,000. The extended runs alone supply the results above.

| Seed | Initial run | Extended updates | Extended run |
| --- | ---: | ---: | ---: |
| [41](results/41) | 1744 / 1752 | 2,200 | 1996 / 1997 |
| [42](results/42) | 1821 / 1843 | 2,200 | 1997 / 1998 |
| [43](results/43) | 1715 / 1715 | 2,200 | 1995 / 1999 |

Each run uses a fresh four-layer transformer with 945,792 parameters. The initial and extended runs share seeds and data. GPU training can vary between runs. These models are separate from the [12-layer Path-Star case study](../docs/BASIN_CASE_STUDY.md).

## Reproduction

To verify the stored results, run `python continual/verify.py` from the repository root with Python 3.10 or newer. It requires only the standard library. The notebook also displays the per-seed comparison without a GPU.

For fresh training on a CUDA runtime with PyTorch 2.6 or newer, run the following from the repository root. The original environment used a Colab T4, PyTorch 2.14.1, Lightning 2.6.6 and NumPy 2.4.6.

```sh
git submodule update --init --depth=1 upstream/NextLat
python -m pip install 'lightning>=2.5,<2.7' numpy
for seed in 41 42 43; do
    python continual/run.py --seed "$seed" --out "output/$seed"
    python continual/subset.py --out "output/$seed"
done
```

### Result files

Each seed directory contains the original learning check (`initial.json`), the full follow-up (`metrics.json` and `scores.bin`), and the paired comparison (`subset.json`). Checkpoint hashes identify the shared parent. Large weights are excluded.

Each full-bank score block is 1,125 bytes in evaluation order. It packs 2,000 old, 2,000 control and 5,000 new correctness bits, most significant bit first. The old sets use manifest order. The new sets use stream position. Subset scores use hex strings with one bit per graph. The verifier recomputes the counts, checks starting predictions across all conditions, and checks the subset against the full bank.
