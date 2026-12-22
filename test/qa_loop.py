"""
QA loop: runs every scored test question through the real chat.py pipeline (retrieval
+ generation, same code paths, same prompt templates) and writes the answers -- and the
context each one was given -- to test_results.db. This script does no judging; grade
the answers afterwards with grade_judgments.py (see results_db.py for the full
pipeline, METHODOLOGY.md for how verdicts are settled).

--context_mode controls where the Context handed to the model comes from:

  retrieval  -- rag_retrieve.Retriever (+ rag_rerank.Reranker unless --no-rerank),
                exactly what production chat.py does. The default.
  none       -- never any context: the "no RAG" ablation arm, measuring how much of
                KjeldChat's performance retrieval buys at all. Stored with has_rag=0,
                so only blackbox judging applies.
  override   -- context comes from --overrides_path (JSONL, one {"question",
                "passage", "status"} object per line; status "ok"/"needs_review" are
                used), never from the retriever -- an "optimal RAG" arm measuring the
                ceiling of single-passage retrieval. Questions without an override fall
                back to no context.

Each run is stored under --model_name (a models row). Rerunning with the same name
resumes: questions already answered are skipped. --overwrite starts that model over,
deleting its answers and judgments.

Run from within test/:
    python3 qa_loop.py --model_name "KjeldChat v10" --checkpoint ../finetune/checkpoints/kjeldchat_v10.pt
    python3 qa_loop.py --model_name "KjeldChat v10 (no RAG)" --context_mode none --checkpoint ...
"""
import argparse
import json
import os
import sys
import time

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rag"))
sys.path.insert(0, os.path.join(HERE, ".."))

from model import GPT, GPTConfig
from chat import continuation_byte_token_ids, stream_reply, RAG_TEMPLATE, QA_TEMPLATE
import results_db


def load_overrides(path):
    overrides = {}
    skipped = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("status") in ("ok", "needs_review") and rec.get("passage"):
                overrides[rec["question"]] = rec["passage"]
            else:
                skipped += 1
    print(f"loaded {len(overrides)} override contexts from {path} ({skipped} skipped)", flush=True)
    return overrides


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True,
                         help="models.name to store the answers under, e.g. 'KjeldChat v10'")
    parser.add_argument("--context_mode", type=str, default="retrieval",
                         choices=["retrieval", "none", "override"])
    parser.add_argument("--overrides_path", type=str, default=None,
                         help="required for --context_mode override")
    parser.add_argument("--checkpoint", type=str,
                         default=os.path.join(HERE, "..", "finetune", "checkpoints", "kjeldchat_v7.pt"))
    parser.add_argument("--tokenizer", type=str,
                         default=os.path.join(HERE, "..", "base", "data", "tokenizer", "tokenizer.json"))
    parser.add_argument("--index_dir", type=str, default=None,
                         help="passage index to retrieve from -- defaults to rag_retrieve.py's "
                              "DEFAULT_INDEX_DIR")
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True,
                         help="rerank the bi-encoder's top-10 with rag/rag_rerank.py's "
                              "cross-encoder, as chat.py does by default")
    parser.add_argument("--min_context_score", type=float, default=2.0,
                         help="2.0 is calibrated for the cross-encoder's logit scale; with "
                              "--no-rerank pass the bi-encoder floor instead (0.55)")
    parser.add_argument("--length", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)
    parser.add_argument("--overwrite", action="store_true",
                         help="delete this model's existing answers and judgments first")
    parser.add_argument("--limit", type=int, default=None,
                         help="only the first N questions (smoke test)")
    parser.add_argument("--db", type=str, default=results_db.DB_PATH)
    args = parser.parse_args()

    if args.context_mode == "override" and not args.overrides_path:
        raise SystemExit("--context_mode override requires --overrides_path")

    conn = results_db.connect(args.db)
    model_id, answered = results_db.prepare_model(
        conn, args.model_name, has_rag=args.context_mode != "none", overwrite=args.overwrite)
    todo = [q for q in results_db.load_questions(conn, args.limit) if q[0] not in answered]
    if not todo:
        print(f"{args.model_name!r} already has an answer for every question -- nothing to do "
              f"(--overwrite to regenerate)")
        return
    if answered:
        print(f"resuming {args.model_name!r}: {len(answered)} answered, {len(todo)} to go", flush=True)

    overrides = load_overrides(args.overrides_path) if args.context_mode == "override" else None

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    no_penalty_ids = continuation_byte_token_ids(tokenizer)

    retriever = None
    if args.context_mode == "retrieval":
        from rag_retrieve import Retriever
        reranker = None
        if args.rerank:
            from rag_rerank import Reranker
            print("loading cross-encoder reranker ...", flush=True)
            reranker = Reranker()
        print("loading retriever ...", flush=True)
        retriever_kwargs = {"reranker": reranker}
        if args.index_dir is not None:
            retriever_kwargs["index_dir"] = args.index_dir
        retriever = Retriever(**retriever_kwargs)

    print(f"loading model on {device} ...", flush=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = GPTConfig(vocab_size=50257, block_size=1024, n_layer=36, n_head=24, n_embd=1536,
                        dropout=0.0, tied=True)
    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    print(f"ready in {time.time()-t0:.1f}s", flush=True)

    missing_overrides = 0
    for i, (qid, q, _category) in enumerate(todo):
        if args.context_mode == "retrieval":
            passage, score = retriever.best_passage(q)
            context = passage if score >= args.min_context_score else None
        elif args.context_mode == "none":
            context = None
        else:
            context = overrides.get(q)
            missing_overrides += context is None

        prompt = (RAG_TEMPLATE.format(context=context, question=q) if context is not None
                  else QA_TEMPLATE.format(question=q))
        ids = tokenizer.encode(prompt).ids
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        reply = "".join(stream_reply(
            model, idx, tokenizer, eot_id, args.length, args.temperature, args.top_k,
            args.repetition_penalty, no_penalty_ids, penalize_from=len(ids)))

        results_db.save_answer(conn, qid, model_id, reply.strip(), context)
        print(f"[{i+1}/{len(todo)}] {q}", flush=True)

    if missing_overrides:
        print(f"\nWARNING: {missing_overrides} questions had no override context and were "
              f"answered without one", flush=True)
    print(f"\nwrote {len(todo)} answers for {args.model_name!r} -- next: "
          f"grade_judgments.py --model_name {args.model_name!r} --verdict_type "
          f"{'whitebox' if args.context_mode != 'none' else 'blackbox'}")


if __name__ == "__main__":
    main()
