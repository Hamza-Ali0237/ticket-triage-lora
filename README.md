# ticket-triage-lora

Fine-tune a small open model with LoRA to turn a consumer complaint into strict JSON with a product and an issue, and measure whether that is worth it compared with simpler options.

```json
{"product": "Debt collection", "issue": "Attempts to collect debt not owed"}
```

## Status

<!-- results:start -->
So far only the baseline has been run, on the 4,000 test complaints. No language model result exists yet, so nothing here says whether fine-tuning is worth it. Intervals are 95% Wilson.

| System | Product exact | Issue exact | Both exact | Macro-F1, product / issue |
| --- | --- | --- | --- | --- |
| Most common labels (reference) | 1,938/4,000 (48.4%, 46.9% to 50.0%) | 952/4,000 (23.8%, 22.5% to 25.1%) | 923/4,000 (23.1%, 21.8% to 24.4%) | 0.059 / 0.010 |
| C: TF-IDF and logistic regression | 3,250/4,000 (81.2%, 80.0% to 82.4%) | 2,114/4,000 (52.8%, 51.3% to 54.4%) | 1,982/4,000 (49.5%, 48.0% to 51.1%) | 0.633 / 0.344 |
<!-- results:end -->

The rules for judging the fine-tune were committed before any model result: [EVAL_PLAN.md](EVAL_PLAN.md). A tie or a loss will be published the same way a win would be.

| | System |
| --- | --- |
| A | Base model, zero-shot |
| B | Base model, few-shot |
| C | TF-IDF and logistic regression |
| D | LoRA fine-tune of the base model |
| E | D merged, quantized to GGUF and served on CPU |

## Data and labels

Public CFPB complaint narratives, September 2023 to August 2026, de-duplicated. 11 products and 37 issues (the last is `Other`). 20,000 training, 1,000 validation and 4,000 test complaints. Source, terms and what is stored here: [docs/DATA.md](docs/DATA.md). Design choices: [docs/DECISIONS.md](docs/DECISIONS.md).

## Run it

Python 3.11 or newer.

```bash
pip install -r requirements-dev.txt && pip install --no-deps -e .
ruff check . && pytest
python -m tests.smoke     # every step once on CPU with a tiny random model
```

With the CFPB zip files in a folder outside the repository:

```bash
python -m ticket_triage.data export --raw <zips> --out <data>
python -m ticket_triage.baseline --data <data> --out results/C --majority-out results/majority
python -m ticket_triage.train_lora --data <data> --out <adapter>
python -m ticket_triage.evaluate_llm --system D --model Qwen/Qwen3-1.7B --revision <revision in configs/train.json> \
    --adapter <adapter> --data <data>/test.jsonl --out results/D --raw <raw outputs>.jsonl
python -m ticket_triage.compare results/D results/C --out results/D_vs_C.json
```

Model weights and raw model outputs stay outside the repository.

## Serve it

Merge and convert (needs a [llama.cpp](https://github.com/ggml-org/llama.cpp) checkout with `llama-quantize` built, plus the `gguf` and `sentencepiece` packages):

```bash
python -m ticket_triage.merge --adapter <adapter> --out <merged>
LLAMA_CPP=<llama.cpp> scripts/to_gguf.sh <merged> <model folder>
docker build -t ticket-triage .
docker run -p 127.0.0.1:8000:8000 -v <model folder>:/model:ro ticket-triage
```

Then open `http://127.0.0.1:8000`. The page has a triage form, a results tab that draws every number from the files in `results/`, and needs nothing from any other host.

| Route | |
| --- | --- |
| `POST /triage` | `{"narrative": "..."}` returns `product`, `issue`, the raw output and latency. Invalid model output is a 502, an unavailable model a 503. Nothing is repaired or retried. |
| `GET /health` | 200 when the model server is ready |
| `GET /api/results` | the saved metrics and comparisons |

The API does not log or store narratives.

## Limits

This is a research demo, not something to make decisions with. Labels are what consumers picked when filing, and some are wrong. Only the first 2,000 characters are read. The full list is in [EVAL_PLAN.md](EVAL_PLAN.md).

## Licence

MIT for the code ([LICENSE](LICENSE)). The data and model weights are not part of this repository and keep their own terms.
