# Exploratory five-pair test with consistent label assignments

Added after the Base length results were known and before scoring these new inputs. Keep the same 384 five-pair prompts without the original preface. Keep all reviews, punctuation, target, and intended within-pair relationship. Only change letters in the preceding five pairs. Within each historical pair either keep both labels or complement both, preserving their relationship.

1. In the aligned condition, the target first review determines a polarity-to-letter assignment. Assign every historical first review by that same code. For positive relationships the historical second reviews also use the code. For negative relationships all second reviews use its inverse. Thus one can classify the target second review using only its polarity and the code for historical second reviews.
2. In the opposed condition both labels in each historical pair are inverted from aligned. The target and its key under the original local scoring stay fixed. Relative to an aligned prompt for the opposite target first label this changes just one visible letter in the target. The local explanation and the globally consistent convention now predict opposite answers. Report both interpretations. The examples alone do not tell a model how to resolve this discrepancy.

Compare with the original randomized first labels on the same 384 items, stratify by positive vs negative relationship, measure target label sensitivity with the exact same histories, and report paired block intervals. No new gate or claim of a unique algorithm.
