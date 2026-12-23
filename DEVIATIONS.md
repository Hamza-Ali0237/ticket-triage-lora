# Deviations

Differences between [EVAL_PLAN.md](EVAL_PLAN.md) or the committed setup and what was run. The plan says to record changes at the end of that file. They are listed here so that the plan stays exactly as registered and the results keep pointing at its commit, `e8fe42e`. Prompts, splits, seeds, metrics and decision rules are unchanged.

## Deviations

1. **Batch size.** Training used `batch_size` 16 with `grad_accum` 1 instead of 8 with 2. The plan says a changed configuration is chosen on validation loss only and that every run is reported. This change was made on projected training time instead, under a 90 minute limit set before any trial. Two trials of 1,600 rows and 100 steps were run: at 8 with 2 the validation loss was 0.1170 and the projection about 97 minutes; at 16 with 1 it was 0.1225 and about 95 minutes. So the setting used scored slightly worse in the trial, and it did not shorten training (the full run took 96 minutes). The number of examples per optimizer step is the same, but rows are grouped into batches differently. There was one full training run.
2. **Latency and memory of system E.** They come from a separate run of 100 requests (the first 100 of the served-model subset) with nothing else running. Accuracy comes from all 500.

Rounding: a rounded figure in the plan differs in the last digit from the final docs (1,938 of 4,000 is 48.4% in the plan and 48.5% in the docs). No result changes.

## Implementation details that do not change results

- The training loss is computed from logits at the answer positions only. Logits for every position of the longest batches did not fit in 16 GB. The value is the same as the model's own loss, and a test checks this.
- Evaluation saves each answer as it arrives and can resume an interrupted run on the same batch boundary. No reported run was resumed.
- One evaluation of system D stopped before writing any result. It was run again from the start with the same settings. No test score had been produced.
- Training used torch 2.14.1, and evaluation, merging and conversion used torch 2.11.0. Both used transformers 5.24.1 and peft 0.22.0.

## Where the plan is silent

- The plan does not select among checkpoints. The adapter at the end of training is used. Its validation loss (0.0757) was also the lowest of those measured (0.095, 0.092 and 0.081 at steps 300, 600 and 900).

## Note on server memory

The llama.cpp server keeps a prompt cache in RAM by default, so its peak memory grows with the number of requests served: 5531 MB after 100 and 10540 MB after 500. The saved figure for E is the one after 100. No request reused a cached prompt: the server logs show every prompt evaluated in full, so latency is not affected.

The serving setup was changed afterwards to turn that cache off (`--cache-ram 0`). The saved results were not rerun or edited.
