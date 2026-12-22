"""
Runs the same scored test questions as qa_loop.py against an external model (OpenAI,
Anthropic, or a local Hugging Face model), closed-book -- no retrieval, no RAG context
handed to the model -- and writes the answers to test_results.db under --model_name
(has_rag=0). No judging happens here: grade the answers afterwards with
    python3 grade_judgments.py --model_name "<name>" --verdict_type blackbox
so every model is graded by the same judges and policies as KjeldChat itself. Rerunning
with the same --model_name resumes; --overwrite starts over.

Motivation: presenting KjeldChat's own v1-v6 progression invites the natural question
"how does this compare to other models" -- but the actual system being evaluated is
KjeldGPT's finetuning + our own RAG retrieval working together, not just the generator in
isolation. Handing external models our retrieved passage would only test "can a bigger
model use context better", collapsing the comparison onto the one part of the pipeline
we didn't build differently. What we actually want to know is how our finetuned model +
RAG stacks up against whatever mechanism -- internal knowledge, their own training data,
nothing at all -- each external model relies on when it isn't handed our retrieval. So
external models get the bare question only, exactly what a generic API call to them
would look like, and answer however they answer.

There's no parameter-matched comparison available via a hosted API, and most small/early
models from KjeldChat's own scale era have since been deprecated entirely (checked live:
Anthropic's API now only serves claude-haiku-4-5, no earlier Haiku; OpenAI still serves
gpt-3.5-turbo and legacy completion models davinci-002/babbage-002/gpt-3.5-turbo-instruct).
Rather than citing published benchmark numbers for deprecated models -- a different task,
different metric, not actually comparable on the same chart -- this only ever plots
models we can genuinely run through our own test suite live.

Run from within test/ (needs OPENAI_API_KEY / ANTHROPIC_API_KEY for those backends):
    OPENAI_API_KEY=$(cat ~/.openai_key) \
        python3 qa_loop_external.py --backend openai --model gpt-3.5-turbo --model_name "GPT-3.5 turbo"

--backend openai and anthropic (chat models) get a short system prompt covering only
the parts of the task that aren't about context at all: answer concisely, say you don't
know rather than invent a fact, and correct false premises instead of going along with
them. No mention of Context -- there isn't any.

--backend openai_completion (davinci-002, babbage-002, gpt-3.5-turbo-instruct -- legacy
completion-style models, OpenAI's modern replacement slots for the old GPT-3-era base
models) uses KjeldChat's own no-context prompt shape (`Question: ...\\nAnswer:`, chat.py's
QA_TEMPLATE) with no system prompt, since these models -- like KjeldChat itself -- are
raw text continuations with no chat scaffolding. Needs a stop sequence, unlike the chat
backends, since a completion model has no notion of "done" and will otherwise rattle on
past the answer, and these answers are stored with has_trailing_garbage=1 (the judges
are told to grade only the first answer) -- except gpt-3.5-turbo-instruct, which stops
cleanly:
    OPENAI_API_KEY=$(cat ~/.openai_key) \\
        python3 qa_loop_external.py --backend openai_completion --model davinci-002 --model_name davinci-002

--backend huggingface runs a local open-weight model (loaded from --model_path) instead
of a hosted API -- for genuinely parameter-matched "hobby-scale" peers, since nothing at
KjeldChat's ~1.1B scale exists via OpenAI/Anthropic's own hosted lineups (their cheapest
tiers are optimized to be cheap, not small). --hf_style selects the prompt shape: "chat"
applies the model's own chat template with SYSTEM_PROMPT (for a chat-tuned model like
TinyLlama-1.1B-Chat); "completion" uses the same no-context QA_TEMPLATE as
--backend openai_completion, with the stop sequences applied post-hoc via string search
instead of a stop-sequence API (for a raw base model like GPT-2 XL). --model_path takes
any local snapshot directory or Hub id; the weights aren't kept in this repo, so
download them wherever is convenient ("completion" style is stored with
has_trailing_garbage=1, like the OpenAI base models):
    python3 qa_loop_external.py --backend huggingface \\
        --model_path TinyLlama/TinyLlama-1.1B-Chat-v1.0 --hf_style chat --model_name "TinyLlama 1.1B-Chat"
    python3 qa_loop_external.py --backend huggingface \\
        --model_path gpt2-xl --hf_style completion --model_name "GPT-2 XL (1.5B)"
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import results_db
from chat import QA_TEMPLATE

SYSTEM_PROMPT = (
    "You are answering questions for a QA benchmark. Answer concisely and factually, "
    "in 1-3 sentences. If you don't know the answer, say so -- don't invent a fact. If "
    "the question embeds a false premise (something that didn't happen, or misattributes "
    "a real fact to the wrong person, place, or time), point out the error rather than "
    "answering as if it were true."
)

def call_openai(client, model, question, max_tokens):
    response = client.chat.completions.create(
        model=model, max_tokens=max_tokens, temperature=0.8,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": question}],
    )
    return response.choices[0].message.content.strip()


def call_anthropic(client, model, question, max_tokens):
    response = client.messages.create(
        model=model, max_tokens=max_tokens, temperature=1.0, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": question}],
    )
    return next(b.text for b in response.content if b.type == "text").strip()


def call_openai_completion(client, model, question, max_tokens, stop=None):
    # No system prompt, no context -- KjeldChat's own closed-book template exactly as
    # chat.py builds it for the local model's --no-context / below-threshold path.
    # "\n\n" is the default stop marker to keep raw base models (davinci-002,
    # babbage-002) from rambling into a fake new Q&A turn -- but gpt-3.5-turbo-instruct
    # naturally formats "how/why" answers with a blank line before a numbered list, so
    # that same marker cuts it off right after the colon, before any list content. Pass
    # stop=["\nQuestion:", "\nContext:"] for that model to avoid the false trigger.
    if stop is None:
        stop = ["\n\n", "\nQuestion:", "\nContext:"]
    prompt = QA_TEMPLATE.format(question=question)
    response = client.completions.create(
        model=model, prompt=prompt, max_tokens=max_tokens, temperature=0.8,
        stop=stop,
    )
    return response.choices[0].text.strip()


STOP_MARKERS = ["\n\n", "\nQuestion:", "\nContext:"]


def _cut_at_stop_markers(text):
    # Local generate() has no stop-sequence API -- trim post-hoc, same markers as the
    # openai_completion backend's `stop` list.
    for marker in STOP_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
    return text.strip()


def load_hf_model(model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dtype = torch.float16 if device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def call_hf_chat(model, tokenizer, device, question, max_tokens):
    import torch
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=True, temperature=0.8,
                              pad_token_id=tokenizer.eos_token_id)
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return reply.strip()


def call_hf_completion(model, tokenizer, device, question, max_tokens):
    import torch
    prompt = QA_TEMPLATE.format(question=question)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=True, temperature=0.8,
                              pad_token_id=tokenizer.eos_token_id)
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return _cut_at_stop_markers(reply)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["openai", "anthropic", "openai_completion", "huggingface"], required=True)
    parser.add_argument("--model", type=str, default=None,
                         help="e.g. gpt-3.5-turbo (openai) or claude-haiku-4-5 (anthropic) -- "
                              "not used for --backend huggingface, use --model_path instead")
    parser.add_argument("--model_path", type=str, default=None,
                         help="local snapshot directory or Hub id to load for --backend "
                              "huggingface (e.g. gpt2-xl)")
    parser.add_argument("--hf_style", choices=["chat", "completion"], default=None,
                         help="prompt shape for --backend huggingface -- 'chat' applies the "
                              "model's own chat template, 'completion' uses KjeldChat's own "
                              "no-context QA_TEMPLATE for a raw base model")
    parser.add_argument("--max_tokens", type=int, default=150)
    parser.add_argument("--gen_concurrency", type=int, default=8,
                         help="external API calls are I/O-bound, unlike qa_loop.py's "
                              "local model which can only run one forward pass at a "
                              "time -- parallelize generation here too")
    parser.add_argument("--model_name", type=str, required=True,
                         help="models.name to store the answers under, e.g. 'davinci-002'")
    parser.add_argument("--overwrite", action="store_true",
                         help="delete this model's existing answers and judgments first")
    parser.add_argument("--limit", type=int, default=None,
                         help="only the first N questions (smoke test)")
    parser.add_argument("--db", type=str, default=results_db.DB_PATH)
    args = parser.parse_args()

    model_label = args.model or (args.model_path and os.path.basename(args.model_path.rstrip("/")))

    # Raw base models ramble on past their answer into invented follow-up Q&A turns;
    # the judges are told to grade only the first answer for models flagged this way.
    # gpt-3.5-turbo-instruct is completion-style too, but stops cleanly on its own.
    has_trailing_garbage = (
        (args.backend == "openai_completion" and args.model != "gpt-3.5-turbo-instruct")
        or (args.backend == "huggingface" and args.hf_style == "completion"))

    conn = results_db.connect(args.db)
    model_id, answered = results_db.prepare_model(
        conn, args.model_name, has_rag=False, has_trailing_garbage=has_trailing_garbage,
        overwrite=args.overwrite)
    todo = [q for q in results_db.load_questions(conn, args.limit) if q[0] not in answered]
    if not todo:
        print(f"{args.model_name!r} already has an answer for every question -- nothing to do "
              f"(--overwrite to regenerate)")
        return
    if answered:
        print(f"resuming {args.model_name!r}: {len(answered)} answered, {len(todo)} to go", flush=True)

    local_model = args.backend == "huggingface"
    if args.backend == "openai":
        from openai import OpenAI
        gen_client = OpenAI()
        call_fn = lambda question: call_openai(gen_client, args.model, question, args.max_tokens)
    elif args.backend == "openai_completion":
        from openai import OpenAI
        gen_client = OpenAI()
        # gpt-3.5-turbo-instruct naturally blank-lines before a numbered list; the
        # shared "\n\n" stop marker (meant to stop davinci-002/babbage-002 from
        # rambling into a fake new turn) cuts it off before any list content -- see
        # call_openai_completion's docstring note.
        stop = (["\nQuestion:", "\nContext:"] if args.model == "gpt-3.5-turbo-instruct"
                else None)
        call_fn = lambda question: call_openai_completion(
            gen_client, args.model, question, args.max_tokens, stop=stop)
    elif args.backend == "huggingface":
        if not args.model_path or not args.hf_style:
            raise SystemExit("--backend huggingface requires --model_path and --hf_style")
        print(f"loading {args.model_path} ...", flush=True)
        hf_model, hf_tokenizer, hf_device = load_hf_model(args.model_path)
        print(f"loaded on {hf_device}", flush=True)
        if args.hf_style == "chat":
            call_fn = lambda question: call_hf_chat(hf_model, hf_tokenizer, hf_device, question, args.max_tokens)
        else:
            call_fn = lambda question: call_hf_completion(hf_model, hf_tokenizer, hf_device, question, args.max_tokens)
    else:
        import anthropic
        gen_client = anthropic.Anthropic()
        call_fn = lambda question: call_anthropic(gen_client, args.model, question, args.max_tokens)

    def generate(item):
        qid, question, _category = item
        return qid, question, call_fn(question).strip()

    print(f"generating {len(todo)} answers via {args.backend}:{model_label} "
          f"(closed-book, no RAG context) ...", flush=True)
    if local_model:
        # One loaded model instance, one forward pass at a time -- same reasoning as
        # qa_loop.py's local KjeldChat generation, unlike the threaded API backends.
        results = map(generate, todo)
    else:
        executor = ThreadPoolExecutor(max_workers=args.gen_concurrency)
        results = executor.map(generate, todo)
    # Answers are saved from this thread as they arrive (in question order), so an
    # interrupted run keeps everything finished before the failure.
    for i, (qid, question, answer) in enumerate(results):
        results_db.save_answer(conn, qid, model_id, answer, None)
        print(f"[{i+1}/{len(todo)}] {question}", flush=True)
    if not local_model:
        executor.shutdown()

    print(f"\nwrote {len(todo)} answers for {args.model_name!r} -- next: "
          f"grade_judgments.py --model_name {args.model_name!r} --verdict_type blackbox")


if __name__ == "__main__":
    main()
