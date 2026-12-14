# Path retention after sequential fine-tuning

This is an exploratory, small-model experiment on the existing [CFS-2 graphs](../manifests/cfs2). It is independent of the historical 12-layer models and the larger eight-seed study design. The starting data snapshot is 058faced6cbfcf510d1ead2b2103b122b8716f80. The NextLat submodule is pinned to 3770be6009cea2b3c455a9ce7f2ca88b504bb955.

## Question

How much of an old path does a transformer retain when a new graph has the same start and goal but requires a different route? Does rehearsal help at a fixed budget of new examples?

1. **Learn the original routes.** Train fresh four-layer NextLat models (width 128, four heads, three-step latent horizon) from seeds 41, 42 and 43. Use the original 2,000 paths and 2,000 unpaired control paths as the first task. Evaluate every 200 updates. Stop at 99.5% exact accuracy in each set or 2,000 updates. Record all seeds. Below 90% on either set, report failure to learn and skip adaptation for that seed.
2. **Change the graphs.** Reset to each seed's saved weights and a fresh AdamW optimizer for every condition. Fine-tune on each bank of 5,000 graphs for 250 updates, with 96 draws per update. The new path can agree or conflict with the old path. The two graphs share either 18 or 8 of 20 directed edges. Use matching row IDs and minibatch draws across conditions.
3. **Test rehearsal.** Take the high-overlap conflict stream and add 32 old examples to each 96-example minibatch. Compare replay from the 2,000 paired paths with replay from the 2,000 unpaired controls. Both variants see the same new graphs in the same order. The replay variants use more examples than plain fine-tuning.
4. **Score.** At updates 0, 50 and 250 record exact five-node accuracy on old, control and new graphs. The primary measure is the fraction of initially correct old routes that become incorrect at step 250. Report new-route accuracy alongside forgetting. Compare the conflict penalty at high and low overlap within each seed, then average across seeds. Report individual seeds. A per-path sample is not an independent training run.

Training uses a single GPU, AdamW (betas 0.9 and 0.95, weight decay 0.01, gradient norm cap 1), learning rate 0.001 for task A and 0.0005 for task B. Task A uses the upstream NextLat loss with answer and EOS cross-entropy, hidden-state prediction and KL, with no document packing. Task B uses only answer and EOS cross-entropy. Each step draws with replacement. Scoring requires all five target nodes to be greedy argmaxes under their correct prefixes. This gives exactly the same success indicator as free greedy decoding for a causal model. EOS is excluded from scoring.

These are training-set retention and acquisition tests on synthetic graphs. They do not measure performance on unseen graphs, human preferences, or language-model memory. The comparison concerns the supplied graph constructions. Edge overlap also changes which parts of the original path can be preserved.

## Follow-up after the initial learning check

The first seed learned 1,744 of the 2,000 paired paths and 1,752 of the 2,000 controls after 2,000 updates. This fell below the 90% minimum, before any retention comparison. The [original plan and runner](https://github.com/stevenybuilder/nextlat_forgetting/tree/bf618f7e1c4d5ea4719217f9b12665e403ab5670/continual) and the original learning curves are retained.

For the follow-up, rerun **all three seeds** from initialization with the original schedule through step 2,000, then reduce the learning rate to 0.0002 for up to 2,000 more steps. Keep the original stopping threshold, all paired fine-tuning conditions, data, and metrics fixed. The initial and extended runs share seeds and data. Only the extended runs enter the comparison. Save per-graph correctness to audit the counts.

No random seed is replaced. The results describe memory for previously trained examples. A correct route must contain all five nodes in order.
