# Experiment 5A · paired natural-language rule use

Frozen before scoring. The symbol enumeration in ICL_review/check_5a.py predates the model evaluation.

## Population and design

Compare Qwen/Qwen2.5-1.5B (8faed761d45a263340a0528343f099c05c9a4323) and Qwen/Qwen2.5-1.5B-Instruct (989aa7980e4cf806f80c7fef2b1adb7bc71aa306). Both receive identical raw Chinese completion strings, no chat wrappers and no generation, to isolate checkpoint differences on a common interface. A native chat check, if run, is secondary. No prompt selection on test outcomes. Prewritten comments are synthetic and unambiguous by design. Do not filter by model success. Verify two single-token continuations A and B on actual strings, score final-position logits, and renormalize within A/B. Ties select A. Do not infer open-generation accuracy or the isolated effect of RLHF.

The fixed seed 2026122405 assigns 24 disjoint material blocks across eight target domains. Each block uses five distinct other domains as histories. Each domain supplies 27 unique reviews plus five held-out reviews per polarity. A triple per domain in each block contains a first review and two alternative second reviews of matching and opposite sentiment. Target sentiment agreement and first label are fully crossed. First labels are balanced by history position across blocks. The mirror condition inverts all five history sentiment relations, leaving the first reviews and labels fixed. Comparing opposite votes with opposite mirrors preserves the entire letter sequence. Flipping a single majority vote without changing the mirror only changes one second label. Each response pair differs only in the new example's label.

- clean: five unanimous votes. A positive vote means that the label agreement matches the sentiment agreement.
- conflict: all 20 equally weighted ordered three-to-two splits. Majority defines the correct rule. Each pattern has three neighbors of opposite majority at Hamming distance one. Use each of the 30 edges once, including 24 with the last pair fixed. No explicit count, vote, or environment identity is provided.
- broken: corrupt unanimous histories by flipping the second label in two or three positions with a balanced mask, scoring against the original environment. A diagnostic for loss of the original association, not an independent sample of conflict prompts.
- masked: replace history texts by the same neutral string, retaining letters. The opposing-rule twin has an identical prompt by construction. Chance performance is a pipeline sanity check.
- nohist: no history. Evaluate dependence on the first label without an environment truth.
- explicit: state the correct same/opposite mapping directly.
- semantic: classify sentiment agreement with both orientations of the A/B response options for all triples.

## Outcomes and gates

Use an A-minus-B logit margin g. Code A as positive, B as negative, and same sentiment as positive. The semantic-aligned response D is the mean of r*a*g over the two first labels. Positive and negative environments require opposite signs. Report accuracy, binary NLL, conditional responses, difference between checkpoints, matched label-string contrasts and effects of changing only the pivotal vote. An effect on margin alone does not establish correct rule switching.

Each material block is one cluster. Average repeated observations within blocks. Use 5,000 paired bootstrap draws, stratifying by target domain and resampling the same blocks for both models, conditions and contrasts. Report 95% percentile intervals and Bonferroni-adjusted intervals over the ten primary gate tests (five per model). Intervals address sampling of these materials conditional on checkpoints and domain set. With only three clusters per domain, domain-wise results are descriptive. The 24-block design is exploratory, not a powered population-level confirmation.

Advance a given model to KV localization only if the adjusted lower limits of all five effects are positive: clean D in the positive environment, negated clean D in the negative environment, conflict accuracy minus 0.60, paired D difference with the last pair held fixed, clean minus broken aligned response strength. Also check each clean target sentiment stratum has the right signs, preserved-letter effects and cross-domain replication. The 60% reference only covers one preselected vote under the balanced five-vote design. It does not cover all adaptive shortcuts. Check the semantic and explicit controls before ruling on failure. Do not retune or select on the held-out test. No KV intervention in this run.
