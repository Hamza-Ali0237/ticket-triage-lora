# Model card: complaint triage LoRA on Qwen3 1.7B

A LoRA adapter for [Qwen3 1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`) that reads a consumer complaint in English and returns `{"product": ..., "issue": ...}`, and the same model merged and quantized to GGUF Q4_K_M. The weights are not stored in this repository.

## Intended use

Research and demonstration: studying how a small fine-tuned model compares with prompting and with a simple text classifier on this task.

## Out of scope

- Any decision about a person, a complaint or a company, including routing without human review.
- Text that is not an English consumer finance complaint. The model always answers with labels from its list, also for unrelated text.
- Legal, financial or compliance advice.
- Ranking or judging companies.

## Data

Consumer Complaint Database of the US Consumer Financial Protection Bureau, complaints received 1 September 2023 to 14 August 2026, exact and sampled near-duplicates removed. 20,000 training, 1,000 validation and 4,000 test complaints. 11 products and 37 issues, the last being `Other`. See [docs/DATA.md](docs/DATA.md).

## Training

One run of one epoch with seed 13, on a single T4 GPU, in half precision. LoRA rank 16, alpha 32, dropout 0.05 on the attention and feed-forward projections. Batch size 16, learning rate 2e-4, weight decay 0.01. Only the first 2,000 characters of a complaint are read. The full configuration is in `configs/train.json`.

## Evaluation

The plan was committed before any model result ([EVAL_PLAN.md](EVAL_PLAN.md), commit `e8fe42e`). Greedy decoding, thinking mode off, one attempt. "Both exact" means product and issue are both right. Differences from the plan are in [DEVIATIONS.md](DEVIATIONS.md).

## Results

Both exact, with 95% Wilson intervals.

| System | Full test set | Subset |
| --- | --- | --- |
| Base model, zero-shot | 381/4,000 (9.5%, 8.7 to 10.5) | 55/500 (11.0%, 8.5 to 14.0) |
| Base model, few-shot | 808/4,000 (20.2%, 19.0 to 21.5) | 101/500 (20.2%, 16.9 to 23.9) |
| TF-IDF and logistic regression | 1,982/4,000 (49.6%, 48.0 to 51.1) | 258/500 (51.6%, 47.2 to 56.0) |
| Fine-tuned (adapter) | 2,171/4,000 (54.3%, 52.7 to 55.8) | 280/500 (56.0%, 51.6 to 60.3) |
| Quantized GGUF, served on CPU | not run | 273/500 (54.6%, 50.2 to 58.9) |

- Fine-tuned against TF-IDF, 4,000 rows: +4.7 points (3.3 to 6.2), a win under the pre-registered rule.
- Quantized against fine-tuned, 500 rows: -1.4 points (-3.4 to +0.6), a tie.
- Quantized against TF-IDF, 500 rows: +3.0 points (-1.2 to +7.2), a tie. By the plan, the served model did not keep the gain. The sample is too small to separate differences of a few points.

## Limitations

One run and one seed. Labels come from the consumer's own choice and are noisy. `Other` has no single meaning, and the adapter does worse on it than the TF-IDF classifier (64 against 90 of 197). On the three most frequent issues the adapter is also behind TF-IDF. One country and time window. The base model may have seen public complaint text. The model was trained on complaints people wrote about real companies and may repeat their biases.

## Licences and terms

- **Base model:** Apache 2.0, copyright 2024 Alibaba Cloud. The adapter and the GGUF are modified versions of it: LoRA training, and for the GGUF also merging and quantization. Anyone passing them on has to include the Apache 2.0 licence text and say that they were changed.
- **Data:** the CFPB says its complaint data is freely available for anyone to use, analyze and build on. The narratives were written by consumers, and this project does not call them public domain. See [docs/DATA.md](docs/DATA.md).
