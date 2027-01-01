# 5A follow-up · demonstration-only completion

Fixed before new scores. This is an exploratory follow-up to the original task. No template selection from the new outputs. Two frozen Qwen2.5-1.5B checkpoints get exactly the same raw completion texts. Instruct with the default single user turn chat template is an interface sensitivity check. No task instructions, definitions, options, or worked explanations in the demonstration-only texts. Retain field names, delimiters and A/B answers. The separately flagged preface condition is the old baseline.

## Single reviews

The intended code is constant across the entire prompt. Change the assignment of positive reviews from A to B within every matched test. Use the 80 reviews held out from the original experiment as queries. Each of 40 disjoint blocks has a positive and negative query from one of eight domains. Its examples use five other domains. Histories mix old and new synthetic items before assignment to positions. Do not filter for model performance. Show the last 0, 1, 5, 10 or 20 items of the same ordered list. Every five-item segment covers all five history domains and has a 3 to 2 class balance. Every nested ten has five of each class. A second history swaps the polarity of the review at every position within the same domain. For 10 and 20 it permutes the same texts. Combined with code reversal this keeps the entire letter string unchanged. Each query has only its own history in context.

At ten shots compare clean with (a) equal averaging of four- and six-error conditions, preserving counts and final example, and (b) flipping only the last answer. Score all relative to the clean assignment. These are sensitivity checks. There is no uniquely prescribed behavior under conflicting evidence.

## Original two-review task

Use all 24 original blocks, both mirrors, both codes and four targets per block. Rerun the 384 old clean texts with their preface. Compare with exactly those texts after removing the preface. Include 0, 1 and 10 pairs, nested with the same suffix. Ten pairs add five synthetic pairs in the same five domains using a recurring vocabulary. Do not interpret this extension as a pure dose effect.

## Outcomes

- Accuracy from the larger A or B logit (ties A) and greedy first-token accuracy over the full vocabulary. Also report first-token A/B coverage. These are not full generated-response evaluations. At zero shots the paired A/B accuracy must be one half, since the identical input has two opposing keys.
- Within each task and checkpoint, estimate matched differences for adjacent nonzero lengths. For singles emphasize five vs one, ten vs five, twenty vs ten, clean vs mixed and vs last-error at ten. For pairs emphasize removing the preface at five. Compare checkpoints within lengths. Include success under both label assignments, success with identical letters but switched evidence and the stricter joint success across both codes and both single targets. Check use of the final letter, plus dependence on the first target label for pairs.
- Report unadjusted descriptive 95% percentile intervals with 10,000 block bootstraps, stratified by target domain. Use paired resamples across conditions and models within each task. Do not pool branches. Repeated targets, mirrors and assignments do not add independent blocks. No formal pass criteria or mechanistic inference.
