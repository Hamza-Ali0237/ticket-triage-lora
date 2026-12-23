# Deviations

Differences between [EVAL_PLAN.md](EVAL_PLAN.md) or the committed setup and what was run. The plan says to record changes at the end of that file. They are listed here so that the plan stays exactly as registered and the results keep pointing at its commit, `e8fe42e`. Prompts, splits, seeds, metrics and decision rules are unchanged.

## Deviations

1. **Batch size.** Training used `batch_size` 16 with `grad_accum` 1 instead of 8 with 2. A trial at the committed values projected about 97 minutes, over the 90 minute limit set for this change. The number of examples per optimizer step is the same, but rows are grouped into batches differently. The change barely shortened training (projected 96 minutes, actual 96). It was made before any validation or test score of the full run existed. There was one full training run.
2. **Latency and memory of system E.** They come from a separate run of 100 requests (the first 100 of the served-model subset) with nothing else running. Accuracy comes from all 500.

## Implementation details that do not change results

- The training loss is computed from logits at the answer positions only. Logits for every position of the longest batches did not fit in 16 GB. The value is the same as the model's own loss, and a test checks this.
- Evaluation saves each answer as it arrives and can resume an interrupted run on the same batch boundary. No reported run was resumed.
- One evaluation of system D stopped before writing any result. It was run again from the start with the same settings. No test score had been produced.
- Training used torch 2.14.1, and evaluation, merging and conversion used torch 2.11.0. Both used transformers 5.24.1 and peft 0.22.0.

## Where the plan is silent

- The plan does not select among checkpoints. The adapter at the end of training is used.
