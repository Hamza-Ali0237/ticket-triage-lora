# Evaluation plan

Written and committed before any model result. Changes after that commit are recorded at the end of this file with the reason, and the results files carry the commit hash of the last change to this file, `prompts/` or `splits.json`.

## Question

Is a LoRA fine-tune of a small open model worth it for turning a complaint narrative into `{"product": ..., "issue": ...}`, compared with prompting the same model or using a simple text classifier?

## Data

- CFPB complaints with a narrative, received 1 September 2023 to 14 August 2026: 2,323,440 rows. Terms and download route are in [docs/DATA.md](docs/DATA.md).
- Exact duplicates (same text after lowercasing and removing redaction marks, digits and punctuation) are collapsed: 1,129,869 unique texts remain. One copy is kept per text, chosen by a seeded hash. 8,018 texts appear with more than one label pair, so some labels are noise.
- A seeded sample of 30,000 unique texts is checked for near-duplicates (word 5-gram Jaccard similarity of 0.8 or more). 1,714 are dropped, one per cluster survives.
- The survivors are shuffled with the seed and cut into test (4,000), validation (1,000) and train (20,000). The served-model subset is 500 of the test examples, fixed in `splits.json`.
- No text or near-duplicate is shared between train, validation and test. The export step checks this and stops if it finds one.

De-duplication changes the class mix. Credit reporting is 71.7% of the raw rows with a narrative but 48.4% of the test set (1,938 of 4,000). Scores here describe distinct complaints, not the raw stream.

## Labels

- 11 products: the database's own products under shorter names.
- 37 issues: the most frequent issues covering 95% of the training split, plus `Other`, which is 954 of 20,000 training rows. Three pairs that are the same issue worded differently on different product forms are merged first ("Closing your account" into "Closing an account", "Trouble using the card" into "Trouble using your card", and the "existing issue" wording of the investigation problem into "existing problem").

## Systems

| | System | Prompt |
| --- | --- | --- |
| A | Base model, zero-shot | `prompts/zero_shot.txt` |
| B | Base model, few-shot with invented examples | `prompts/few_shot.txt` |
| C | TF-IDF (word 1 and 2 grams) and one logistic regression per field | none |
| D | LoRA fine-tune of the base model | `prompts/finetune.txt` |
| E | D merged, quantized to GGUF Q4_K_M, served by llama.cpp on CPU | `prompts/finetune.txt` |

The base model and its revision are in `configs/train.json`. Always answering the most common training labels is also scored, as a reference line and not as a competitor.

Every system reads the first 2,000 characters of the narrative (11.1% of narratives are longer).

## Settings

- Seed 13 for splits, training and the bootstrap.
- A, B, D, E: greedy decoding, at most 96 new tokens, thinking switched off, one attempt. A and B use the same settings as D.
- C: the regularization strength is chosen per field from 0.3, 1, 3 and 10 on the validation split.
- D: one training run with the committed config. If it is changed, the choice is made on validation loss only, and every run is reported here. A run that crashed is restarted with the same config.
- Nothing is chosen, edited or rerun on the basis of test results. Prompts are not revised after seeing them.

## Metrics

Each proportion is given as a count, a total and a 95% Wilson interval.

- **Valid JSON on first try:** the whole output is exactly one object with the two keys and both values in the label sets. No repair, no retry.
- **Product exact, issue exact, both exact.** An invalid output is wrong on all three. The headline metric is both exact.
- **Macro-F1** for product and for issue, over the labels present in the gold data.
- **Paired comparison** on both exact: difference in points, a paired bootstrap interval (10,000 resamples, seed 13) and an exact McNemar p-value.
- **E only:** latency per request (median and 95th percentile, one request at a time, no prompt cache) and the model server's memory, with the CPU count.

## Decision rules

The main comparison is D against whichever of A, B and C scores highest on both exact on the full test set. Picking it on the test set favours the alternative slightly, never the fine-tune.

- **Win:** D is higher by at least 2 points and the lower end of the bootstrap interval is above 0.
- **Loss:** the upper end of the interval is below 0.
- **Tie:** anything else, including a real but smaller than 2 point gain.

A tie or a loss is reported as a negative result: the fine-tune was not worth it for this task. It is published the same way a win would be. The McNemar p-value is reported next to the verdict and does not change it.

The cost of quantization is D against E on the 500 subset, with the same paired statistics. If D wins but E no longer beats the best alternative on the subset by the same rule, the headline says that the served model did not keep the gain. With 500 examples that comparison is much less precise than the main one.

## Limits known in advance

- Labels are what the consumer picked when filing.
- One training run, so variation between runs is not measured.
- The base model may have seen public complaint text before.
- One country, one time window, and published narratives are not a sample of all consumers.

## Changes after registration

None.
