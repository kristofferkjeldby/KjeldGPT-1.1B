---
license: mit
language:
  - en
pipeline_tag: text-generation
tags:
  - gpt
  - causal-lm
  - question-answering
  - rag
  - trained-from-scratch
  - pytorch
base_model: kristofferkjeldby/KjeldGPT-1.1B
---

# KjeldChat 1.1B

A Q/A-finetuned variant of [KjeldGPT 1.1B](https://huggingface.co/kristofferkjeldby/KjeldGPT-1.1B),
a 1.1B-parameter GPT trained from scratch. It answers questions in a fixed
`Question: ... / Answer: ...` format instead of continuing prose, and it is designed to
answer **from a retrieved passage**, not from parametric memory.

This repo holds checkpoint **v7**, the production checkpoint. The evaluated production
setup ("v9") is these weights with the repo's current retrieval and sampling defaults:
an `ms-marco-MiniLM-L-12-v2` cross-encoder reranking the top 10 passages, temperature
0.3, repetition penalty 1.1 -- what `chat.py` and the Space use.

Source, RAG index builder, and evaluation harness:
**https://github.com/kristofferkjeldby/KjeldGPT-1.1B**

## This is not a `transformers` model

The weights are a plain `safetensors` dump of a custom `nn.Module` defined in
[`model.py`](https://github.com/kristofferkjeldby/KjeldGPT-1.1B/blob/main/model.py).
`AutoModelForCausalLM.from_pretrained` will not work. Load it with the repo's own
architecture:

```python
import json
from safetensors.torch import load_file
from model import GPT, GPTConfig   # from github.com/kristofferkjeldby/KjeldGPT-1.1B

config = GPTConfig(**{k: v for k, v in json.load(open("config.json")).items()
                      if k != "model_type"})
model = GPT(config)      # re-creates the tied head.weight / tok_emb.weight alias
model.load_state_dict(load_file("model.safetensors"), strict=False)
model.eval()
```

`strict=False` is required and expected — `head.weight` is deliberately absent, since
it shares storage with `tok_emb.weight` under `tied=True` and `safetensors` will not
serialize aliased tensors. The alias is restored by `GPT.__init__` before loading.

Tokenizer (a `tokenizers` JSON, identical to the base model's — finetuning does not
retrain it):

```python
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizer.json")
```

## Prompt format

The model was finetuned on exactly two templates, and it degrades badly outside them.

Closed-book:

```
Question: {question}
Answer:
```

With a retrieved passage — **this is the intended path**:

```
Context: {context}
Question: {question}
Answer:
```

Generation stops at the end of the answer. A ready-made REPL that does retrieval,
prompting and streaming for you is
[`chat.py`](https://github.com/kristofferkjeldby/KjeldGPT-1.1B/blob/main/chat.py); a
browser UI over the same pipeline is `chat_gui.py`.

## The retrieval half is not in this repo

These weights are half the system. The other half is a passage index built from
Wikipedia's community-curated
[Vital Articles (Level 5, ~45k titles)](https://en.wikipedia.org/wiki/Wikipedia:Vital_articles),
fetched live via the MediaWiki API, embedded with `all-MiniLM-L6-v2` and reranked with
a `ms-marco-MiniLM-L-6-v2` cross-encoder. Rebuild it from the GitHub repo with
`rag/fetch_vital_articles.py` + `rag/embed_passages.py` — the ~45k-title input list is
tracked there, so the index is reproducible. Used closed-book, this model is much
weaker than the numbers below suggest.

## Finetuning

Resumed from the base checkpoint (never chained on top of a previous finetune) over a
synthetic Q/A corpus of ~51,200 pairs generated *from real Wikipedia passages*:
grounded Q/A, deliberately non-factual no-context pairs, ~4,000 false-premise
correction pairs, a grounding corpus targeting demonstrated context-discarding
failures, and a value-discrimination corpus targeting picking the specific value a
question asks for over the most salient one nearby. Batch size 8, peak LR 1e-5
(cosine to 1e-6), dropout 0.2. Training and validation are split by source passage,
not by individual Q/A pair, so validation measures the model on passages it never
trained on -- what it actually faces at inference. The promoted checkpoint is step
**2,700** of a 3,789-step run, chosen by evaluation score rather than by early
stopping (see `finetune/FINETUNE_PARAMS.md`'s "Checkpoint selection").

Both the finetuning corpus and the RAG index are Wikipedia-only, even though the base
model's pretraining corpus is Gutenberg + Wikipedia: Gutenberg passages — novels,
first-person narrative, bibliography pages — made unreliable context and could outrank
a better Wikipedia match on sheer corpus volume. Full rationale:
[`finetune/FINETUNE_PARAMS.md`](https://github.com/kristofferkjeldby/KjeldGPT-1.1B/blob/main/finetune/FINETUNE_PARAMS.md).

## Evaluation

396 scored questions -- 346 factual (plain lookups, complex phrasing, open "how/why")
and 50 false-premise -- answered by every model and graded by the same panel: three
Llama 3.3 70B judges, with Claude settling disagreements and a manual review pass
([`test/METHODOLOGY.md`](https://github.com/kristofferkjeldby/KjeldGPT-1.1B/blob/main/test/METHODOLOGY.md)).
Policy `high_school`: a wrong added detail fails an otherwise-correct answer.
**Blackbox**: question in, answer out. KjeldChat's retrieval is invisible in the
comparison and no external model was handed a passage.

| Model | Correct / 396 |
|---|---|
| GPT-3.5 turbo | 384 |
| GPT-3.5 turbo-instruct | 370 |
| Llama 3.2 1B + KjeldChat's finetuning corpus and RAG | 256 |
| davinci-002 | 231 |
| **KjeldChat 1.1B + RAG** | **186** |
| TinyLlama-1.1B-Chat | 117 |
| babbage-002 | 115 |
| GPT-2 XL (1.5B) | 77 |
| KjeldChat 1.1B, retrieval off | 71 |

It clears a model larger than itself (GPT-2 XL), an instruction-tuned model of the same
size (TinyLlama) and babbage-002, and lands below davinci-002. Retrieval is most of
that: with it switched off, the same weights score 71. The Llama 3.2 1B row runs the
identical finetuning corpus, recipe and RAG on a base model with ~450x more pretraining
-- the gap is the base model alone.

False-premise handling is its least reliable trained behavior: of 50 questions
embedding a false premise, KjeldChat corrects 3 and accepts 47 (inventing a supporting
fact rather than flagging the error), against TinyLlama's 7, davinci-002's 9 and the
Llama 3.2 1B variant's 12. The ~4,000 targeted training pairs
(`finetune/data/generate_false_premise_*.py`) teach the shape of a correction, but
spotting a false premise needs the fact itself -- what a 1.1B model has least room for.

## Intended use and limitations

A hobby project and a learning exercise, published openly in that spirit. Not a
product; no safety tuning.

- **Give it context.** Closed-book, a 1.1B model trained on 7.4B tokens confabulates
  confidently. Everything about this project's design assumes retrieval.
- **Stay in the prompt format.** Multi-turn conversation, system prompts, and
  instruction-following in general were never trained and do not work.
- It will still sometimes ignore a correct retrieved passage and answer from memory —
  the failure mode the grounding corpus targets and has reduced, not eliminated.
- English only. Inherits the biases of unfiltered Wikipedia and Gutenberg text.

## License

MIT, for the code and these weights. Wikipedia-derived training content is CC BY-SA.
