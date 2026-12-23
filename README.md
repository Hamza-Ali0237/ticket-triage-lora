![Customer complaint triage: the fine-tune beats a TF-IDF baseline on 4,000 complaints](docs/img/hero.png)

# ticket-triage-lora

Fine-tune a small open model with LoRA to turn a consumer complaint into strict JSON with a product and an issue, and measure whether that is worth it for this task compared with simpler options.

```json
{"product": "Debt collection", "issue": "Attempts to collect debt not owed"}
```

The base model is [Qwen3 1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), trained on a single T4 GPU. The quantized model is served on a CPU by llama.cpp, with a small API and web page in front. This is a research demo.

## How it works

![Seven steps from raw complaints to a served model](docs/img/pipeline.png)

## Results

The rules for judging the fine-tune were committed before any model result: [EVAL_PLAN.md](EVAL_PLAN.md) (commit `e8fe42e`). "Both exact" is the headline metric. An answer that is not exactly the expected JSON counts as wrong. Intervals are 95% Wilson.

| | System |
| --- | --- |
| A | Base model, zero-shot |
| B | Base model, few-shot with invented examples |
| C | TF-IDF and logistic regression |
| D | LoRA fine-tune of the base model |
| E | D merged, quantized to GGUF Q4_K_M, served by llama.cpp on CPU |

![Share of complaints with both labels right, per system, with 95% intervals](docs/img/results.png)

### Full test set, 4,000 complaints

| System | Product exact | Issue exact | Both exact | Macro-F1, product / issue | Valid JSON |
| --- | --- | --- | --- | --- | --- |
| Most common labels (reference) | 1,938/4,000 (48.5%, 46.9 to 50.0) | 952/4,000 (23.8%, 22.5 to 25.1) | 923/4,000 (23.1%, 21.8 to 24.4) | 0.059 / 0.010 | 4,000/4,000 (100.0%, 99.9 to 100.0) |
| A | 2,481/4,000 (62.0%, 60.5 to 63.5) | 442/4,000 (11.1%, 10.1 to 12.1) | 381/4,000 (9.5%, 8.7 to 10.5) | 0.454 / 0.039 | 3,542/4,000 (88.6%, 87.5 to 89.5) |
| B | 2,744/4,000 (68.6%, 67.1 to 70.0) | 855/4,000 (21.4%, 20.1 to 22.7) | 808/4,000 (20.2%, 19.0 to 21.5) | 0.480 / 0.081 | 3,775/4,000 (94.4%, 93.6 to 95.0) |
| C | 3,250/4,000 (81.3%, 80.0 to 82.4) | 2,114/4,000 (52.9%, 51.3 to 54.4) | 1,982/4,000 (49.6%, 48.0 to 51.1) | 0.633 / 0.344 | 4,000/4,000 (100.0%, 99.9 to 100.0) |
| D | 3,377/4,000 (84.4%, 83.3 to 85.5) | 2,204/4,000 (55.1%, 53.6 to 56.6) | 2,171/4,000 (54.3%, 52.7 to 55.8) | 0.732 / 0.475 | 4,000/4,000 (100.0%, 99.9 to 100.0) |

E was not run on the full test set.

### Served-model subset, 500 of those complaints

| System | Product exact | Issue exact | Both exact | Macro-F1, product / issue | Valid JSON |
| --- | --- | --- | --- | --- | --- |
| Most common labels (reference) | 239/500 (47.8%, 43.5 to 52.2) | 109/500 (21.8%, 18.4 to 25.6) | 107/500 (21.4%, 18.0 to 25.2) | 0.059 / 0.010 | 500/500 (100.0%, 99.2 to 100.0) |
| A | 302/500 (60.4%, 56.0 to 64.6) | 59/500 (11.8%, 9.3 to 14.9) | 55/500 (11.0%, 8.5 to 14.0) | 0.429 / 0.044 | 438/500 (87.6%, 84.4 to 90.2) |
| B | 334/500 (66.8%, 62.6 to 70.8) | 102/500 (20.4%, 17.1 to 24.2) | 101/500 (20.2%, 16.9 to 23.9) | 0.475 / 0.105 | 465/500 (93.0%, 90.4 to 94.9) |
| C | 404/500 (80.8%, 77.1 to 84.0) | 275/500 (55.0%, 50.6 to 59.3) | 258/500 (51.6%, 47.2 to 56.0) | 0.609 / 0.336 | 500/500 (100.0%, 99.2 to 100.0) |
| D | 419/500 (83.8%, 80.3 to 86.8) | 283/500 (56.6%, 52.2 to 60.9) | 280/500 (56.0%, 51.6 to 60.3) | 0.704 / 0.458 | 500/500 (100.0%, 99.2 to 100.0) |
| E | 419/500 (83.8%, 80.3 to 86.8) | 276/500 (55.2%, 50.8 to 59.5) | 273/500 (54.6%, 50.2 to 58.9) | 0.703 / 0.422 | 500/500 (100.0%, 99.2 to 100.0) |

### Paired comparisons on both exact

Differences are in percentage points, with a paired bootstrap 95% interval and an exact McNemar p-value. The outcome follows the rule in the plan: a win needs a gain of at least 2 points with the whole interval above 0, a loss needs the whole interval below 0, and anything else is a tie.

| Comparison | Rows | Both exact | Difference | Right on one side only | McNemar p | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| D against C (main comparison) | 4,000 | 2,171 against 1,982 | +4.7 (+3.3 to +6.2) | 529 against 340 | 1.5e-10 | **win** |
| E against D (cost of quantization) | 500 | 273 against 280 | -1.4 (-3.4 to +0.6) | 10 against 17 | 0.25 | **tie** |
| E against C (served model) | 500 | 273 against 258 | +3.0 (-1.2 to +7.2) | 64 against 49 | 0.19 | **tie** |

C scored highest of A, B and C on the full test set, so it is the alternative that D is judged against.

## Reading the results

- **D wins the main comparison, and the served model did not keep the gain.** That second part is the outcome the plan requires: D beats C, but E does not beat C by the same rule, and a tie counts as a negative result.
- **What that tie means.** E was tested on 500 rows only and is statistically tied with both D and C. A sample of this size cannot separate differences of a few points. It does not prove that the gain was lost, and it does not show that it was kept. Running E on all 4,000 rows is a possible next step.
- **Prompting the same base model is far worse than the fine-tune.** 381 and 808 of 4,000 against 2,171.
- **The margin over the simple classifier is modest but clear:** 4.7 points on all 4,000 rows. The gains are larger on rare classes. Macro-F1 goes from 0.633 to 0.732 for product and from 0.344 to 0.475 for issue.
- **Not everywhere.** In a breakdown made after the results, grouping by how often a label occurs in the test set, D and C are level on the three most common products (2,584 and 2,582 of 2,923) and D is ahead on the others (793 against 668 of 1,077). On the three most common issues D is behind (1,160 against 1,217 of 1,941) and on the other issues it is ahead (1,044 against 897 of 2,059).
- **This is one task.** Nothing here says that fine-tuning is worth it in general.

## Latency and memory

The evaluation run of E, on 4 virtual CPUs (Intel Xeon, 2.2 GHz), over 100 requests one at a time: median 9.1 s, 95th percentile 16.2 s, peak server memory 5,531 MB.

The served setup on a laptop (Intel CPU, `-ngl 0`), measured through the API with invented texts, 12 requests per length:

| Complaint length | Median | Range |
| --- | --- | --- |
| One sentence | 2.4 s | 1.8 to 2.8 s |
| 1,000 characters | 5.8 s | 4.6 to 6.2 s |
| 2,000 characters | 9.2 s | 8.4 to 10.4 s |

**Prompt cache.** llama.cpp keeps finished prompts in RAM by default, so memory grows with the number of requests: in the evaluation run of E it reached 5,531 MB after 100 requests and 10,540 MB after 500. The serving setup now turns the cache off (`--cache-ram 0`). Over 120 requests of 2,000 characters on the laptop:

| | First request | Highest reading |
| --- | --- | --- |
| Previous serving flags: cache on, 4 slots, prompt reuse allowed | 2,296 MB | 7,617 MB |
| Current serving flags: cache off, 1 slot, no reuse | 2,294 MB | 2,299 MB |

The E figures above were measured with the cache on.

## Run it

Python 3.11 or newer.

```bash
pip install -r requirements-dev.txt && pip install --no-deps -e .
ruff check . && pytest
python -m tests.smoke     # every step once on CPU with a tiny random model
```

## Reproduce

Get the CFPB zip files listed in [docs/DATA.md](docs/DATA.md) into a folder outside the repository. Install torch for your hardware first. The base model revision is in `configs/train.json`.

```bash
python -m ticket_triage.data export --raw <zips> --out <data>
python -m ticket_triage.baseline --data <data> --out results/C --majority-out results/majority
python -m ticket_triage.train_lora --data <data> --out <adapter>
# A and B: the same command without --adapter
python -m ticket_triage.evaluate_llm --system D --model Qwen/Qwen3-1.7B --revision <revision> \
    --adapter <adapter> --data <data>/test.jsonl --out results/D --raw <raw>/D.jsonl
python -m ticket_triage.merge --adapter <adapter> --out <merged>
LLAMA_CPP=<llama.cpp> scripts/to_gguf.sh <merged> <model folder>
# E: with llama-server running on the quantized model
python -m ticket_triage.evaluate_llm --system E --model <merged> --url http://127.0.0.1:8080 \
    --data <data>/subset.jsonl --out results/E --raw <raw>/E.jsonl
python -m ticket_triage.compare results/D results/C --out results/D_vs_C.json
```

The conversion needs a [llama.cpp](https://github.com/ggml-org/llama.cpp) checkout with `llama-quantize` built, plus the `gguf` and `sentencepiece` packages. The published numbers used llama.cpp commit `ee3a819`. Model weights and raw model outputs stay outside the repository.

## Serve it

![The triage page answering an invented complaint](docs/img/triage.png)

With Docker, using a model folder that holds `model-q4_k_m.gguf` and `served_prompt.json`:

```bash
docker build -t ticket-triage .
docker run -p 127.0.0.1:8000:8000 -v <model folder>:/model:ro ticket-triage
```

The Dockerfile was not built or tested here.

Without Docker, in two terminals:

```bash
llama-server -m <model folder>/model-q4_k_m.gguf --host 127.0.0.1 --port 8080 -c 4096 --parallel 1 --cache-ram 0
SERVED_PROMPT=<model folder>/served_prompt.json uvicorn ticket_triage.serve:app --port 8000
```

Then open `http://127.0.0.1:8000`. The page has a triage form, a results tab that draws its numbers from the files in `results/`, and needs nothing from any other host.

| Route | |
| --- | --- |
| `POST /triage` | `{"narrative": "..."}` returns `product`, `issue`, the raw output and latency. Invalid model output is a 502, an unavailable model a 503. Nothing is repaired or retried. |
| `GET /health` | 200 when the model server is ready |
| `GET /api/results` | the saved metrics and comparisons |

The API does not log or store narratives.

## Deviations

What was run differently from the plan is listed in [DEVIATIONS.md](DEVIATIONS.md). The main one: training used a batch size of 16 without gradient accumulation instead of 8 with accumulation over 2 steps. It was chosen on projected training time, not on validation loss as the plan requires, and it scored slightly worse in a short trial.

## Limitations

- A research demo, not something to make decisions with.
- One training run with one seed. The intervals reflect the number of test complaints, not variation between runs.
- Labels are what consumers picked when filing. Some are wrong or ambiguous, and identical texts sometimes carry different labels.
- `Other` groups the issues outside the 36 most frequent ones, so it has no single meaning. It is 197 of the 4,000 test complaints, and D got 64 of them right against 90 for C.
- E was scored on 500 complaints, not 4,000.
- The test set is de-duplicated, so its class mix differs from the raw database.
- Only the first 2,000 characters are read, by every system.
- One country and one time window. Published narratives are not a sample of all consumers.
- The base model may have seen public complaint text before.

## Data and terms

Public complaint narratives from the Consumer Complaint Database of the US Consumer Financial Protection Bureau, received September 2023 to August 2026, de-duplicated: 20,000 for training, 1,000 for validation and 4,000 for testing, with 11 products and 37 issues. Narratives were removed from the live database in September 2026 and are available from the CFPB narratives archive. The repository holds no narratives. Source and terms: [docs/DATA.md](docs/DATA.md). Design choices: [docs/DECISIONS.md](docs/DECISIONS.md). Model details: [MODEL_CARD.md](MODEL_CARD.md).

## Licence

MIT for the code ([LICENSE](LICENSE)). The base model is under Apache 2.0. The data and model weights are not part of this repository and keep their own terms.
