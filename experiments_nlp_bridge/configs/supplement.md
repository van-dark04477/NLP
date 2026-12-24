# Exploratory diagnostic addendum

Written while the primary run is in progress, before opening task scores. These measurements are excluded from the gate and cannot rescue failed tests. No prompt search. Keep the original test set and both raw checkpoints. Also evaluate native Instruct chat.

- Classify 432 single texts as positive or negative under both A/B orientations. Separates one-text judgments from sentiment comparison. Report accuracy and how often both orientations succeed.
- For all 192 explicit-rule queries, insert the true agreement status immediately before the two texts. Check how far the explicit mapping works when the semantic relation is provided.
- For all 192 explicit-rule queries, directly request the correct operation on the first label (same or different), bypassing both sentiment and rule interpretation. Report full results and both-target-label success. An easier prompt changes wording and task complexity together. These probes do not identify a causal bottleneck or test the historical mechanism.
- Split semantic controls by option order and whether the pair comes from the history or target. Inspect copy preference and paired failures. Use the same stratified paired bootstrap as the main analysis for descriptive intervals.
