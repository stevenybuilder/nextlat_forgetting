# Can replay preserve old routes while new routes are learned?

The first model to reach the learning threshold in the initial run solved just 200 of the 5,000 new high-overlap conflict graphs after 250 updates. A large retention loss in this setting can also reflect general disruption. This **exploratory follow-up** uses a smaller update set to measure retention alongside successful acquisition. Its numbers are separate from the full-bank comparison.

- Reuse each of the three extended-run parents and the same 250-update budget, optimizer, batch order and metric definitions.
- Walk the high-overlap conflicting stream in its existing order. Take the first 256 distinct probe IDs and their first new graphs, independent of any model outputs. Each new graph shares 18 of the original 20 edges, has the same start and goal, and changes the correct route.
- Compare plain fine-tuning on 96 new examples per step with two equal-budget rehearsal conditions. Each adds 32 examples drawn with replacement from either the 256 matched old routes or 256 unrelated control routes. Pair controls by the original row index.
- Count exact routes in each set and count pairs where **both** the old and the new route are correct. Also report full-bank retention and control performance. Evaluate before fine-tuning, at step 50, and at step 250. Average within-seed percentages across the three runs, with no seed substitutions.
- These graphs are training examples. This test asks whether the model can store both mappings with targeted rehearsal. It does not test automatic memory selection or generalization to unseen graphs.
