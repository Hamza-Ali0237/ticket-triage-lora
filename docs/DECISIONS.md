# Decisions

Why the project works the way it does. The evaluation rules themselves are in [EVAL_PLAN.md](../EVAL_PLAN.md).

## Base model: Qwen3 1.7B

**Candidates**, from their model cards, checked on 23 December 2026. All three are Apache 2.0 with no gating notice.

| Model | Size on the card | Notes |
| --- | --- | --- |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 1.7B (about 2.0B stored parameters) | llama.cpp support stated; thinking mode can be switched off in the chat template |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | 3B | llama.cpp named; thinking mode can be switched off |
| [Granite 4.0 1B](https://huggingface.co/ibm-granite/granite-4.0-1b) | 1.6B | no thinking mode; the card does not mention llama.cpp |

[Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B) was left out: it is a multimodal model with a hybrid architecture and its card asks for a development build of transformers.

**Decision.** Qwen3 1.7B, pinned to one revision in `configs/train.json`. It is the smallest of the group with stated llama.cpp support, which matters for serving on a CPU, and a well-trodden architecture for PEFT.

**Cost.** It is not the newest model. A newer or larger one might score higher as a base model and change how much the fine-tune adds.

## Chat template

Thinking mode is switched off (`enable_thinking=False`), which makes the template add an empty think block before the answer. Training, evaluation and serving build the prompt with one function, and a test checks the training tokens against the inference string byte for byte. The API has no tokenizer, so the merge step writes the text before and after the narrative to `served_prompt.json`. Narratives cannot add chat control tokens: `<|` is broken up first.

## LoRA without 4-bit loading

A model of this size fits in 16 GB of GPU memory in half precision, so training is plain LoRA. 4-bit loading would add a second source of difference between the trained and the served model.

## A biased split, found and fixed

The first version ordered each unique text by the lowest hash among its copies. Texts copied thousands of times then sorted to the front, which was the test slice: Credit reporting was 63.9% of test and 58.3% of train. Unique texts are now ordered by a hash of the text itself and shuffled again after near-duplicate removal (48.5% and 48.5%). This was found and fixed before the plan was committed and before any result existed. It had to be fixed because the order came from the number of copies: the test set would have been filled with the most copied texts, and every score would have described that slice instead of distinct complaints.

## No prompt cache in serving

llama.cpp keeps finished prompts in RAM by default, so server memory grows with the number of requests. Complaints rarely repeat, so the cache is switched off (`--cache-ram 0`), and the API asks for no reuse (`cache_prompt: false`). The second of these is also how system E was evaluated; the server's RAM cache was still on then. The cost is that the fixed part of the prompt is computed again for every request. One slot (`--parallel 1`) serves one request at a time.

## One container

The API and the llama.cpp server run in one container with one public port. The model folder is mounted, so the image holds no weights.
