# KjeldGPT

A GPT trained from scratch on a combined Gutenberg + Wikipedia corpus (**KjeldGPT
1.1B**), plus a Q/A-finetuned variant (**KjeldChat 1.1B**) that answers questions in a
fixed `Question: ...\nAnswer: ...` format instead of just continuing prose, grounded by
retrieval-augmented generation (RAG) over a Wikipedia-only passage index (`chat.py`,
`rag/rag_retrieve.py`) rather than trying to recall facts from thin parametric memory.

The Q/A finetuning corpus and the RAG passage index are both Wikipedia-only, even
though the base model's own pretraining corpus stays the combined Gutenberg +
Wikipedia one described above (see `finetune/FINETUNE_PARAMS.md`'s "Wikipedia-only"
section for why: Gutenberg -- novels, first-person narratives, bibliography pages --
made unreliable RAG Context next to a Wikipedia article, and could out-score a better
Wikipedia match purely on corpus volume).

The base model is a means, not the end -- it's locked in place once trained (no
backtracking on days of compute), and everything that actually matters for the
finished product happens downstream of it: `finetune/` adapts it into a Q/A model,
`rag/` builds the passage database it answers from, and `test/` measures whether any
of that is actually working. Four features, one shared architecture (`model.py`):

```
.
├── model.py                  shared GPT implementation -- base training, finetuning,
│                              and chat.py all import this
├── chat.py                   terminal REPL against the finetuned model + RAG
├── chat_gui.py                browser-based (Gradio) chat UI -- same pipeline as
│                              chat.py, reuses its prompt templates/streaming directly
├── completion.py              REPL against the base model (raw text continuation --
│                              a test script now, not the deliverable)
├── logo.png
├── requirements.txt
├── LICENSE
│
├── base/                     everything for training the base model (KjeldGPT 1.1B)
│   ├── data/                  corpus prep (download -> clean -> train tokenizer -> tokenize)
│   │   ├── gutenberg/
│   │   │   ├── clean_gutenberg_dataset.py
│   │   │   └── clean_gutenberg/    (gitignored -- cleaned Gutenberg .txt files)
│   │   ├── wikipedia/
│   │   │   ├── clean_wikipedia_dataset.py
│   │   │   └── clean_wikipedia/    (gitignored -- cleaned Wikipedia .txt shards)
│   │   ├── vocab_dataset.py    trains the tokenizer jointly over both dirs above
│   │   └── tokenize_dataset.py
│   ├── base_train.py          pretraining loop
│   ├── BASE_PARAMS.md         corpus/model/hyperparameter reference for the pretrain run
│   ├── convert_to_safetensors.py  exports a checkpoint as safetensors + config.json
│   │                          + tokenizer.json, for publishing on Hugging Face --
│   │                          serves both models (--checkpoint/--out_dir), since
│   │                          both training scripts save the same dict shape
│   ├── MODEL_CARD.md          the Hugging Face card for KjeldGPT 1.1B -- tracked
│   │                          here, copied into hf_export/ at upload time
│   ├── checkpoints/           (gitignored -- base model weights)
│   └── insights/              (gitignored except plot_insights.py -- training logs/plots)
│       └── plot_insights.py   regenerates plots/ from logs/train_run.log (run from anywhere)
│
├── finetune/                  everything for Q/A-finetuning the base model (KjeldChat 1.1B)
│   ├── data/                  Q/A corpus generation (generate -> shuffle -> tokenize)
│   │   ├── generate_qa.py                          grounded Q/A from real Wikipedia passages
│   │   ├── generate_no_context_qa.py               no-context, non-factual Q/A pairs
│   │   ├── generate_false_premise_qa.py            with-context false-premise correction
│   │   ├── generate_false_premise_no_context_qa.py closed-book false-premise correction
│   │   │                                           (grounded in rag/'s Vital passages)
│   │   ├── generate_grounding_qa.py                targets demonstrated grounding
│   │   │                                           failures (graded in test_results.db)
│   │   │                                           with stricter, no-embellishment pairs
│   │   ├── generate_discrimination_qa.py           targets value-selection failures --
│   │   │                                           several questions per passage, each
│   │   │                                           resolving to a different same-type
│   │   │                                           value (usually a year)
│   │   ├── shuffle_finetune.py        --group_by_context splits by whole passage, not pair
│   │   └── tokenize_finetune.py       also writes a prompt/answer loss mask;
│   │                                  --group_val_by_context matches the split above
│   ├── finetune_train.py      finetuning loop (resumes a base checkpoint, never chains
│   │                          finetunes on top of finetunes; --snapshot_every saves a
│   │                          checkpoint every N steps for a post-hoc sweep)
│   ├── FINETUNE_PARAMS.md
│   ├── MODEL_CARD.md           the Hugging Face card for KjeldChat 1.1B
│   ├── checkpoints/            (gitignored -- finetuned model weights)
│   └── insights/               (gitignored except plot_insights.py -- finetuning logs/plots)
│       └── plot_insights.py
│
├── rag/                       everything for the RAG passage database chat.py retrieves from
│   ├── rag_retrieve.py         query-time retrieval over the passage index
│   ├── rag_rerank.py            cross-encoder reranking of the bi-encoder's top-10
│   │                           candidates -- the bi-encoder is a topical-similarity
│   │                           measure and repeatedly mis-ranks the specific right
│   │                           passage below a topically-similar wrong one
│   ├── fetch_vital_articles.py  the passage source: fetches real, live article text
│   │                           for Wikipedia's own community-curated Vital Articles
│   │                           (Level 5, ~45k titles) list via the MediaWiki API --
│   │                           deliberately not Claude-generated (see role note below).
│   │                           Chosen over a bulk full-dump chunking approach after
│   │                           head-to-head testing (test/qa_loop.py): the curated,
│   │                           much smaller pool scores far higher on precision since
│   │                           it isn't competing against millions of irrelevant
│   │                           passages for top-1
│   ├── embed_passages.py       embeds passages for the retrieval index (--passages_file
│   │                           for fetch_vital_articles.py's output, the current path;
│   │                           --wikipedia_dir for the legacy bulk-dump chunking mode)
│   ├── models/                 (gitignored -- local all-MiniLM-L6-v2 + cross-encoder
│   │                           snapshots; third-party weights, re-downloadable, see
│   │                           rag_retrieve.py's EMBED_MODEL_PATH comment)
│   └── data/                   mostly gitignored -- embeddings.npy, passages.txt,
│                               meta.json, and primary_articles/'s fetched passage
│                               JSONL are all rebuildable and large (the raw extracts
│                               alone are 1.1GB). The one tracked file is
│                               primary_articles/vital_level5_titles.txt, the ~45k-title
│                               input list that makes the fetch reproducible
│
├── spaces/                    the Hugging Face Space -- chat_gui.py's pipeline served
│   │                          publicly, generated from these sources rather than
│   │                          hand-maintained in a second repo
│   ├── app.py                  Space entrypoint: downloads weights/index/encoders from
│   │                           the Hub into the paths rag/ already looks in, then
│   │                           reuses chat_gui.build_respond_fn unchanged, wrapped in
│   │                           @spaces.GPU for ZeroGPU
│   ├── requirements.txt        inference-only deps (no anthropic/openai/matplotlib --
│   │                           none of it runs at inference, and every wheel is
│   │                           cold-start latency on a Space that sleeps)
│   ├── README.md               the Space card (YAML frontmatter + what to expect)
│   ├── build_space.py          assembles build/ from the files above + model.py,
│   │                           chat.py, chat_gui.py, rag/'s two retrieval modules
│   └── build/                  (gitignored -- regenerate with build_space.py)
│
└── test/                       evaluation harness -- generates real chat.py answers (via
    │                           chat.py's own retrieval + generation code paths), then
    │                           grades them with a judge panel rather than by hand
    ├── test_results.db          the results: every scored question with its grading
    │                           criteria, every model's answers (+ retrieved context),
    │                           and every judge verdict -- the project's track record
    ├── METHODOLOGY.md           how a verdict is settled: 3-judge panel -> Claude
    │                           arbitration of splits -> manual corrections
    ├── results_db.py            shared DB access for the scripts below
    ├── questions.py             the question bank the DB's questions were loaded from
    ├── generate_questions.py    generates additional test questions via Claude
    ├── qa_loop.py               generates KjeldChat answers into the DB -- with live
    │                           retrieval (default), no context (--context_mode none,
    │                           the no-RAG ablation) or fixed contexts (override)
    ├── qa_loop_external.py      generates external models' answers into the DB,
    │                           closed-book (GPT-2 XL, TinyLlama, OpenAI models)
    ├── grade_judgments.py       grades a model's answers, whitebox or blackbox, under
    │                           both policies, with three self-hosted Llama 3.3 70B judges
    ├── resolve_disagreements.py sends judge splits to Claude for a final verdict
    ├── manual_review.py         spot-check game for catching wrong settled verdicts
    ├── smoketest.py             invariant checks over the DB's verdicts
    ├── audit_rag_relevance.py   one-off audit of grounding-failure verdicts
    ├── diagnose_rag_precision.py  deeper look at "wrong context" failures: is a
    │                           relevant passage in the corpus at all, just ranked
    │                           wrong (lookup issue -- what rag_rerank.py targets), or
    │                           genuinely missing (data/coverage issue)?
    ├── plot_whitebox_trend.py   whitebox verdicts across v1-v9 -- *why* answers failed
    ├── plot_blackbox_trend.py   blackbox verdicts across v1-v9
    ├── plot_model_comparison.py KjeldChat against the external baselines
    └── plots/                   the three charts above -- tracked, like the DB: they
                                are the project's results, not regenerable run artifacts
```

Claude's role in this project is deliberately bounded to three places: generating
synthetic Q/A pairs *from* real content (`finetune/data/generate_*.py`, all grounded in
either a real Wikipedia passage or a real retrieved-context/model-failure case, never
invented from Claude's own knowledge), coding assistance, and testing (`test/`) --
never as the source of factual passage content itself. A gap in the RAG corpus gets
patched with real fetched Wikipedia text (`rag/fetch_vital_articles.py`), not a passage
Claude wrote from its own memory -- otherwise the model would just be restating a
bigger model's knowledge instead of its own from-scratch training.

## Results

![KjeldChat vs. external models](test/plots/model_comparison.png)

396 scored questions -- 346 factual (plain lookups, complex syntax, open explanatory)
and 50 false-premise -- answered by every model and graded by the same judges under the
same policy (`high_school`: a wrong added detail fails an otherwise-correct answer; see
`test/METHODOLOGY.md` for the grading pipeline). This is a **blackbox** comparison:
question in, answer out. KjeldChat's own retrieval is invisible here, exactly as it
would be to someone testing unknown systems, and no external model is handed a
retrieved passage. Handing them one would only measure "can a bigger model read
context", which is the one part of the pipeline that isn't the point.

| Model | Correct (of 396) |
|---|---:|
| KjeldChat 1.1B, no RAG | 71 |
| GPT-2 XL (1.5B) | 77 |
| babbage-002 | 115 |
| TinyLlama 1.1B-Chat | 117 |
| **KjeldChat 1.1B + RAG (v9)** | **186** |
| davinci-002 | 231 |
| Llama 3.2 1B + KjeldChat's finetuning corpus and RAG | 256 |
| GPT-3.5 turbo-instruct | 370 |
| GPT-3.5 turbo | 384 |

KjeldChat clears GPT-2 XL, babbage-002 and TinyLlama 1.1B-Chat, and lands below
davinci-002 and the GPT-3.5 pair. Retrieval is most of that: the same finetuned model
with retrieval switched off scores 71. The Llama 3.2 1B row puts a base model with
~450x more pretraining under the identical finetuning corpus, recipe and RAG -- the gap
to KjeldChat is the base model alone. (Its finetuning script has since been removed
from this repo; its answers and verdicts stay in the DB.)

False-premise handling is the weakest of its trained behaviors: of 50 questions
embedding a false premise, KjeldChat corrects 3 (TinyLlama 7, davinci-002 9, Llama 3.2
1B 12). The ~4,000 targeted training pairs (`finetune/data/generate_false_premise_*.py`)
teach the shape of a correction, but noticing a false premise needs the fact itself,
and that is exactly what a 1.1B model has least room for.

`test/plots/whitebox_trend.png` tracks the whitebox view across v1-v9 -- the same
answers split into *why* each one failed (retrieval missed it, retrieved the wrong
passage, or had the right passage and didn't use it), which is what drove each fix.
Reproduce the charts with `test/plot_model_comparison.py`, `test/plot_whitebox_trend.py`
and `test/plot_blackbox_trend.py`.

## Setup

```
pip install -r requirements.txt
```

Training and finetuning both expect a CUDA GPU (see `base/BASE_PARAMS.md` /
`finetune/FINETUNE_PARAMS.md` for the actual hardware used); `chat.py` /
`completion.py` fall back to CPU.

## Running the pipelines

Each stage script documents its own invocation in its module docstring, and each
`data/` directory expects to be run from within itself (`cd base/data`,
`cd finetune/data`). Full corpus stats, hyperparameters, and rationale live in
`base/BASE_PARAMS.md` and `finetune/FINETUNE_PARAMS.md` -- start there.

Quick tour once checkpoints exist:
```
python completion.py            # talk to the base model (raw text continuation)
python chat.py                  # talk to the finetuned model + RAG (Q/A format, spoken aloud)
python chat_gui.py              # same pipeline as chat.py, served as a browser chat UI
```

Evaluating a new checkpoint (from within `test/`; the judges need the vLLM tunnel
described in `grade_judgments.py`):
```
python3 qa_loop.py --model_name "KjeldChat v10" --checkpoint ../finetune/checkpoints/kjeldchat_v10.pt
python3 grade_judgments.py --model_name "KjeldChat v10" --verdict_type whitebox
python3 grade_judgments.py --model_name "KjeldChat v10" --verdict_type blackbox
python3 resolve_disagreements.py      # settle judge splits
python3 smoketest.py                  # invariant checks
```

## What's not tracked

`base/checkpoints/`, `finetune/checkpoints/`, `base/data/` corpus files,
`rag/data/` (the RAG index, kept separate from the base model's own training data),
`rag/models/`, and both `insights/` dirs' logs/plots are all gitignored -- see
`.gitignore`. Checkpoints are multi-GB and personal to whoever ran the training;
`rag/models/` is third-party sentence-transformer weights, not this project's work;
each `insights/plots/` regenerates from its sibling `logs/train_run.log` via its
`plot_insights.py`.

Everything ignored is reproducible from what is tracked: the data-prep scripts rebuild
the corpora, `rag/fetch_vital_articles.py` + `embed_passages.py` rebuild the passage
index from the tracked `vital_level5_titles.txt`, and the two `*_train.py` scripts
retrain the models. What is tracked is the source, the parameters
(`BASE_PARAMS.md`/`FINETUNE_PARAMS.md`), and the full evaluation track record
(`test/test_results.db`, `test/plots/`) -- the DB is about 30MB.

Model weights are published separately on Hugging Face rather than committed here:

- [`kristofferkjeldby/KjeldGPT-1.1B`](https://huggingface.co/kristofferkjeldby/KjeldGPT-1.1B) -- the base model
- [`kristofferkjeldby/KjeldChat-1.1B`](https://huggingface.co/kristofferkjeldby/KjeldChat-1.1B) -- the finetuned model (v7)

`base/convert_to_safetensors.py` produces the `safetensors` + `config.json` +
`tokenizer.json` export for both:

```
cd base
python3 convert_to_safetensors.py                        # -> base/hf_export
python3 convert_to_safetensors.py \
    --checkpoint ../finetune/checkpoints/kjeldchat_v7.pt \
    --out_dir ../finetune/hf_export                      # -> finetune/hf_export
```

Neither `hf_export/` is tracked (they're rebuildable from a checkpoint), but the two
`MODEL_CARD.md` files are -- copy one in as `README.md` before uploading, so the card
lives under version control alongside the code it documents rather than only on the
Hub. Note that these are custom-architecture weights, not `transformers` models: they
load via this repo's own `model.py`, and both cards lead with that.

## License

MIT -- see `LICENSE`.
