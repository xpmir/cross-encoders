#!/usr/bin/env python3
"""Script to inspect the Sampler and batchwise_collate output for InfoNCE Stage-2 fine-tuning.

Usage:
    # Basic inspection with default cluster path:
    uv run python scripts/inspect_infonce_batch.py

    # Custom path, batch size, and negatives per query:
    uv run python scripts/inspect_infonce_batch.py \
        --path /lustre/fsn1/projects/rech/npl/commun/micev2/jobs/pointwise_distillation.flattenandshuffledataset/8aadfd95d33069eaa4d5362691e49e48ec6dd990434bea8cbf2008dc64b8e0ee/shuffled_dataset \
        --batch-size 4 \
        --negatives-per-query 7 \
        --show-text
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure src/ is importable
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

import torch
from datasets import load_from_disk
from xp_utils import setup_logging
from samplers import PreShuffledLateOnDataset
from xpmir.letor.trainers.batchwise import batchwise_collate
from xpmir.letor.distillation.listwise import distillation_listwise_collate

setup_logging(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("inspect_infonce_batch")


def truncate(text: str, max_len: int = 80) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def inspect_batch(
    dataset_path: str,
    batch_size: int = 4,
    negatives_per_query: int = 7,
    sampled_inbatch_negs: int = 0,
    seed: int = 0,
    num_batches: int = 1,
    show_text: bool = False,
    tokenizer_name: str = "cross-encoder/ettin-reranker-68m-v1",
    query_prompt: str = "[Q] ",
    doc_prompt: str = "[D] ",
    num_tokenized_samples: int = 3,
    max_length: int = 512,
):
    path = Path(dataset_path).expanduser()
    if not path.exists():
        logger.error(
            "Dataset path does not exist: %s\n"
            "If running locally, specify a local path or run this script on the cluster.",
            path,
        )
        sys.exit(1)

    logger.info("Loading Arrow dataset from %s...", path)
    hf_dataset = load_from_disk(str(path))
    num_rows = len(hf_dataset)
    columns = hf_dataset.column_names

    logger.info("Dataset loaded successfully: %d total rows", num_rows)
    logger.info("Columns found (%d): %s", len(columns), columns)

    # Detect negative columns
    neg_cols = [c for c in columns if c.startswith("negative_")]
    total_negatives = len(neg_cols)
    if total_negatives == 0:
        total_negatives = 10
        logger.warning(
            "No 'negative_*' columns found matching pattern, assuming total_negatives=%d",
            total_negatives,
        )
    else:
        logger.info(
            "Detected %d hard negative columns (%s .. %s)",
            total_negatives,
            neg_cols[0],
            neg_cols[-1],
        )

    if negatives_per_query > total_negatives:
        raise ValueError(
            f"negatives_per_query ({negatives_per_query}) cannot exceed total_negatives ({total_negatives})"
        )

    # Optional Tokenizer loading
    tokenizer = None
    if tokenizer_name and tokenizer_name.lower() != "none":
        try:
            from transformers import AutoTokenizer

            logger.info("Loading tokenizer '%s'...", tokenizer_name)
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
            logger.info("Tokenizer loaded successfully (vocab_size=%d).", getattr(tokenizer, "vocab_size", 0))
        except Exception as e:
            logger.warning(
                "Could not load tokenizer '%s': %s. (Skipping tokenized pair display).",
                tokenizer_name,
                e,
            )

    logger.info(
        "Initializing PreShuffledLateOnDataset (batch_size=%d, negatives_per_query=%d/%d, seed=%d)...",
        batch_size,
        negatives_per_query,
        total_negatives,
        seed,
    )

    sampler_ds = PreShuffledLateOnDataset(
        hf_dataset,
        negatives_per_query=negatives_per_query,
        total_negatives=total_negatives,
        seed=seed,
        global_batch_size=batch_size,
    )

    # Single shard iteration
    shard_iter = sampler_ds.iter_shard(shard_id=0, num_shards=1)
    import random as py_random
    rng = py_random.Random(seed)

    for b_idx in range(num_batches):
        print("\n" + "=" * 90)
        print(f" BATCH #{b_idx + 1} (Batch Size = {batch_size}, Negatives/Query = {negatives_per_query})")
        print("=" * 90)

        # 1. Collect samples from Sampler
        samples = []
        for _ in range(batch_size):
            samples.append(next(shard_iter))

        print("\n--- [1] SAMPLER OUTPUT (ListwiseDistillationSample items) ---")
        for q_idx, sample in enumerate(samples):
            q_text = sample.query["text_item"].text
            pos_doc = sample.documents[0]
            neg_docs = sample.documents[1:]

            print(f"\n[Query {q_idx}]")
            print(f"  • Query text:    {q_text if show_text else truncate(q_text, 100)}")
            print(
                f"  • Positive doc:  (score={pos_doc.score}) "
                f"{pos_doc.document['text_item'].text if show_text else truncate(pos_doc.document['text_item'].text, 100)}"
            )
            print(f"  • Negatives ({len(neg_docs)} sampled):")
            for n_idx, neg in enumerate(neg_docs):
                neg_text = neg.document["text_item"].text
                print(
                    f"      - Neg #{n_idx + 1} (score={neg.score}): "
                    f"{neg_text if show_text else truncate(neg_text, 90)}"
                )

        # 2. Run Collation
        if sampled_inbatch_negs > 0:
            print(f"\n--- [2] COLLATE OUTPUT (distillation_listwise_collate with sampled_inbatch_negs={sampled_inbatch_negs}) ---")
            listwise_inputs = distillation_listwise_collate(
                samples, sampled_inbatch_negs=sampled_inbatch_negs
            )
            records = listwise_inputs["records"]
            teacher_scores = listwise_inputs["teacher_scores"]
            docs_per_q = 1 + negatives_per_query + sampled_inbatch_negs
            total_pairs = batch_size * docs_per_q
            cartesian_pairs = batch_size * batch_size * (1 + negatives_per_query)

            print(f"• Collation mode:          Listwise with sampled in-batch negatives")
            print(f"• Container type:          {type(records).__name__}")
            print(f"• Number of queries (B):   {batch_size}")
            print(f"• Mined hard negatives (K):{negatives_per_query}")
            print(f"• Sampled in-batch negs (M):{sampled_inbatch_negs}")
            print(f"• Candidate pool per query:{(batch_size - 1) * (1 + negatives_per_query)} other documents in batch")
            print(f"• Total docs per query (L):{docs_per_q} (1 positive + {negatives_per_query} hard + {sampled_inbatch_negs} in-batch)")
            print(f"• Total pairs scored:      {total_pairs} (vs {cartesian_pairs} Cartesian -> {cartesian_pairs / total_pairs:.1f}x compute reduction)")
            print(f"• Teacher scores shape:    {tuple(teacher_scores.shape)} (dtype={teacher_scores.dtype})")

            # Matrix preview
            print("\n• Teacher Scores Preview (rows=queries, cols=documents):")
            col_headers = ["P"] + [f"H{k}" for k in range(negatives_per_query)] + [f"IB{m}" for m in range(sampled_inbatch_negs)]
            max_cols = min(teacher_scores.shape[1], 16)
            header_str = "       " + " ".join(f"{h:>5}" for h in col_headers[:max_cols])
            if max_cols < teacher_scores.shape[1]:
                header_str += f" ... +{teacher_scores.shape[1] - max_cols} more"
            print(header_str)
            print("       " + "-" * (len(header_str) - 7))
            for r in range(batch_size):
                row_vals = [f"{int(teacher_scores[r, c].item()):>5}" for c in range(max_cols)]
                if max_cols < teacher_scores.shape[1]:
                    row_vals.append("  ...")
                print(f" Q{r:<3} |" + " ".join(row_vals))

            # Display sampled in-batch negative documents per query
            records_list = list(records)
            print("\n• Collated Lists per Query (Sampled In-Batch Negatives):")
            for q_idx in range(batch_size):
                q_records = records_list[q_idx * docs_per_q : (q_idx + 1) * docs_per_q]
                q_text = q_records[0].query["text_item"].text
                print(f"\n  [Query {q_idx}] {q_text if show_text else truncate(q_text, 80)}")
                print(f"    • Sampled in-batch negatives ({sampled_inbatch_negs} docs):")
                for m_idx in range(sampled_inbatch_negs):
                    ib_item = q_records[1 + negatives_per_query + m_idx]
                    ib_text = ib_item.document["text_item"].text

                    # Trace which query in the batch this doc originated from
                    orig_source = "other query doc"
                    for orig_q_idx, orig_sample in enumerate(samples):
                        if orig_q_idx != q_idx:
                            if orig_sample.documents[0].document["text_item"].text == ib_text:
                                orig_source = f"Positive of Q{orig_q_idx}"
                                break
                            for k_idx, neg_doc in enumerate(orig_sample.documents[1:]):
                                if neg_doc.document["text_item"].text == ib_text:
                                    orig_source = f"Hard Neg #{k_idx+1} of Q{orig_q_idx}"
                                    break

                    print(
                        f"        - IB #{m_idx + 1} (target={ib_item.relevance:.1f}, origin={orig_source}): "
                        f"{ib_text if show_text else truncate(ib_text, 85)}"
                    )

            # Selected pairs for tokenization (listwise)
            selected_pairs = []
            pos_q = rng.randint(0, batch_size - 1)
            q_recs = records_list[pos_q * docs_per_q : (pos_q + 1) * docs_per_q]
            selected_pairs.append({
                "type": "POSITIVE PAIR",
                "raw_q": q_recs[0].query["text_item"].text,
                "raw_d": q_recs[0].document["text_item"].text,
                "target": 1.0,
                "desc": f"Query Q{pos_q} paired with its own positive doc",
                "index_desc": f"Listwise (row={pos_q}, col=0)",
            })

            hard_q = rng.randint(0, batch_size - 1)
            k_idx = rng.randint(0, negatives_per_query - 1)
            q_recs_hard = records_list[hard_q * docs_per_q : (hard_q + 1) * docs_per_q]
            selected_pairs.append({
                "type": "MINED HARD NEGATIVE PAIR",
                "raw_q": q_recs_hard[1 + k_idx].query["text_item"].text,
                "raw_d": q_recs_hard[1 + k_idx].document["text_item"].text,
                "target": 0.0,
                "desc": f"Query Q{hard_q} paired with mined hard negative #{k_idx + 1}",
                "index_desc": f"Listwise (row={hard_q}, col={1 + k_idx})",
            })

            ib_q = rng.randint(0, batch_size - 1)
            m_idx = rng.randint(0, sampled_inbatch_negs - 1)
            q_recs_ib = records_list[ib_q * docs_per_q : (ib_q + 1) * docs_per_q]
            ib_item = q_recs_ib[1 + negatives_per_query + m_idx]
            selected_pairs.append({
                "type": "SAMPLED IN-BATCH NEGATIVE PAIR",
                "raw_q": ib_item.query["text_item"].text,
                "raw_d": ib_item.document["text_item"].text,
                "target": 0.0,
                "desc": f"Query Q{ib_q} paired with sampled in-batch negative #{m_idx + 1}",
                "index_desc": f"Listwise (row={ib_q}, col={1 + negatives_per_query + m_idx})",
            })
        else:
            print("\n--- [2] COLLATE OUTPUT (batchwise_collate -> BatchwiseInputs) ---")
            batch_inputs = batchwise_collate(samples)
            records = batch_inputs["records"]

            num_queries = len(records.unique_topics)
            num_docs = len(list(records.unique_documents))
            relevances = records.relevances

            print(f"• Container type:          {type(records).__name__}")
            print(f"• Number of queries (B):   {num_queries}")
            print(
                f"• Number of docs (B + B*K): {num_docs} "
                f"({batch_size} positives + {batch_size * negatives_per_query} hard negatives)"
            )
            print(f"• Cartesian product shape: (queries={num_queries}, documents={num_docs})")
            print(f"• Total pairs scored:      {num_queries * num_docs}")
            print(f"• Relevances matrix shape: {tuple(relevances.shape)} (dtype={relevances.dtype})")

            # Verify matrix structure
            pos_block = relevances[:, :batch_size]
            neg_block = relevances[:, batch_size:]
            is_diag_eye = torch.equal(pos_block, torch.eye(batch_size))
            is_neg_zero = torch.equal(neg_block, torch.zeros(batch_size, batch_size * negatives_per_query))

            print(f"\n• Matrix Structure Verification:")
            print(f"  - First {batch_size}x{batch_size} block is Identity (eye):    {is_diag_eye}")
            print(f"  - Remaining {batch_size}x{batch_size * negatives_per_query} block is All-Zeros: {is_neg_zero}")

            print("\n• Relevances Matrix Preview (rows=queries, cols=documents):")
            # Format a clean ASCII grid of the relevances matrix
            col_headers = [f"P{i}" for i in range(batch_size)] + [
                f"N{q}_{k}" for q in range(batch_size) for k in range(negatives_per_query)
            ]

            # Truncate headers for preview if wide
            max_cols_preview = min(relevances.shape[1], batch_size + min(6, batch_size * negatives_per_query))
            preview_headers = col_headers[:max_cols_preview]
            if max_cols_preview < relevances.shape[1]:
                preview_headers.append(f"... +{relevances.shape[1] - max_cols_preview} more")

            header_str = "       " + " ".join(f"{h:>5}" for h in preview_headers)
            print(header_str)
            print("       " + "-" * (len(header_str) - 7))

            for r in range(batch_size):
                row_vals = [f"{int(relevances[r, c].item()):>5}" for c in range(max_cols_preview)]
                if max_cols_preview < relevances.shape[1]:
                    row_vals.append("  ...")
                print(f" Q{r:<3} |" + " ".join(row_vals))

            print("\n• InfoNCE Loss Semantics:")
            print(f"  - For each query Q_i:")
            print(f"      Positive document:  Pos_i (target = 1.0)")
            print(f"      In-batch negatives: Pos_j for all j != i ({batch_size - 1} docs, target = 0.0)")
            print(f"      Hard negatives:     Neg_j_k for all queries & k ({batch_size * negatives_per_query} docs, target = 0.0)")
            print(f"      Total candidates:   {1 + (batch_size - 1) + batch_size * negatives_per_query} docs per query")

            # Selected pairs for tokenization (Cartesian)
            selected_pairs = []
            pos_q = rng.randint(0, batch_size - 1)
            selected_pairs.append({
                "type": "POSITIVE PAIR (Diagonal)",
                "raw_q": records.unique_topics[pos_q]["text_item"].text,
                "raw_d": records.unique_documents[pos_q]["text_item"].text,
                "target": 1.0,
                "desc": f"Query Q{pos_q} paired with its own positive doc P{pos_q}",
                "index_desc": f"Cartesian index: (row={pos_q}, col={pos_q})",
            })

            if batch_size > 1:
                inbatch_q = rng.randint(0, batch_size - 1)
                other_pos = rng.choice([j for j in range(batch_size) if j != inbatch_q])
                selected_pairs.append({
                    "type": "IN-BATCH NEGATIVE PAIR (Off-diagonal positive)",
                    "raw_q": records.unique_topics[inbatch_q]["text_item"].text,
                    "raw_d": records.unique_documents[other_pos]["text_item"].text,
                    "target": 0.0,
                    "desc": f"Query Q{inbatch_q} paired with another query's positive doc P{other_pos}",
                    "index_desc": f"Cartesian index: (row={inbatch_q}, col={other_pos})",
                })

            hard_q = rng.randint(0, batch_size - 1)
            hard_d = rng.randint(batch_size, num_docs - 1)
            hard_neg_offset = hard_d - batch_size
            orig_q = hard_neg_offset // negatives_per_query
            orig_k = hard_neg_offset % negatives_per_query
            selected_pairs.append({
                "type": "MINED HARD NEGATIVE PAIR",
                "raw_q": records.unique_topics[hard_q]["text_item"].text,
                "raw_d": records.unique_documents[hard_d]["text_item"].text,
                "target": 0.0,
                "desc": f"Query Q{hard_q} paired with hard negative N{orig_q}_{orig_k} (mined for Q{orig_q})",
                "index_desc": f"Cartesian index: (row={hard_q}, col={hard_d})",
            })

        # 3. Tokenized pairs inspection
        if tokenizer is not None and num_tokenized_samples > 0:
            print("\n" + "-" * 90)
            print(f"--- [3] TOKENIZED PAIR EXAMPLES (Tokenizer: {tokenizer_name}) ---")
            print("-" * 90)

            for p_idx, pair_info in enumerate(selected_pairs[:num_tokenized_samples]):
                raw_q = pair_info["raw_q"]
                raw_d = pair_info["raw_d"]

                q_with_prompt = f"{query_prompt}{raw_q}"
                d_with_prompt = f"{doc_prompt}{raw_d}"

                encoded = tokenizer(
                    q_with_prompt,
                    d_with_prompt,
                    truncation=True,
                    max_length=max_length,
                    return_attention_mask=True,
                    return_token_type_ids=True,
                )

                input_ids = encoded["input_ids"]
                token_type_ids = encoded.get("token_type_ids")
                attention_mask = encoded.get("attention_mask")
                tokens = tokenizer.convert_ids_to_tokens(input_ids)
                decoded_str = tokenizer.decode(input_ids, clean_up_tokenization_spaces=False)

                print(f"\n[Example #{p_idx + 1}] {pair_info['type']}")
                print(f"  • Description:         {pair_info['desc']}")
                print(f"  • Index:               {pair_info['index_desc']} -> target = {pair_info['target']}")
                print(f"  • Formatted Query:     {q_with_prompt if show_text else truncate(q_with_prompt, 100)}")
                print(f"  • Formatted Document:  {d_with_prompt if show_text else truncate(d_with_prompt, 100)}")
                print(f"  • Total tokens:        {len(input_ids)} tokens (max_length={max_length})")

                # Tokens preview (first 18 tokens ... last 8 tokens)
                if len(tokens) <= 26:
                    tok_str = "[" + ", ".join(repr(t) for t in tokens) + "]"
                    ids_str = "[" + ", ".join(str(i) for i in input_ids) + "]"
                else:
                    head_toks = ", ".join(repr(t) for t in tokens[:18])
                    tail_toks = ", ".join(repr(t) for t in tokens[-8:])
                    tok_str = f"[{head_toks}, ... (+{len(tokens)-26} more), {tail_toks}]"

                    head_ids = ", ".join(str(i) for i in input_ids[:18])
                    tail_ids = ", ".join(str(i) for i in input_ids[-8:])
                    ids_str = f"[{head_ids}, ... (+{len(input_ids)-26} more), {tail_ids}]"

                print(f"  • Tokens:              {tok_str}")
                print(f"  • Input IDs:           {ids_str}")
                if token_type_ids is not None:
                    q_tok_count = sum(1 for tid in token_type_ids if tid == 0)
                    d_tok_count = sum(1 for tid in token_type_ids if tid == 1)
                    if d_tok_count > 0:
                        print(f"  • Segment token_type:  {q_tok_count} query tokens (type 0), {d_tok_count} doc tokens (type 1)")
                    else:
                        print(f"  • Segment token_type:  all {len(token_type_ids)} tokens type 0 (single segment / ModernBERT)")
                if attention_mask is not None:
                    print(f"  • Non-padding mask:    {sum(attention_mask)}/{len(attention_mask)}")
                print(f"  • Decoded sequence:    {decoded_str if show_text else truncate(decoded_str, 120)}")

        print("=" * 90)


def main():
    parser = argparse.ArgumentParser(
        description="Inspect PreShuffledLateOnDataset sampler and batchwise_collate for InfoNCE training."
    )
    parser.add_argument(
        "--path",
        type=str,
        default="/lustre/fsn1/projects/rech/npl/commun/micev2/jobs/pointwise_distillation.flattenandshuffledataset/8aadfd95d33069eaa4d5362691e49e48ec6dd990434bea8cbf2008dc64b8e0ee/shuffled_dataset",
        help="Path to the saved Arrow shuffled dataset.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of queries per batch (default: 4 for readable inspection, use 16 for training size).",
    )
    parser.add_argument(
        "--negatives-per-query",
        type=int,
        default=7,
        help="Number of hard negatives sampled per query (default: 7).",
    )
    parser.add_argument(
        "--sampled-inbatch-negs",
        type=int,
        default=0,
        help="Number of in-batch negatives to sample per query in listwise collation (default: 0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Sampling seed (default: 0).",
    )
    parser.add_argument(
        "--num-batches",
        type=int,
        default=1,
        help="Number of batches to inspect (default: 1).",
    )
    parser.add_argument(
        "--show-text",
        action="store_true",
        help="Display full query and document texts without truncation.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="cross-encoder/ettin-reranker-68m-v1",
        help="Tokenizer name or path to inspect tokenized pairs (default: cross-encoder/ettin-reranker-68m-v1, use 'none' to disable).",
    )
    parser.add_argument(
        "--query-prompt",
        type=str,
        default="[Q] ",
        help="Prompt prefix prepended to queries (default: '[Q] ').",
    )
    parser.add_argument(
        "--doc-prompt",
        type=str,
        default="[D] ",
        help="Prompt prefix prepended to documents (default: '[D] ').",
    )
    parser.add_argument(
        "--num-tokenized-samples",
        type=int,
        default=3,
        help="Number of random tokenized pair examples to display (default: 3).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length for tokenization (default: 512).",
    )
    args = parser.parse_args()

    inspect_batch(
        dataset_path=args.path,
        batch_size=args.batch_size,
        negatives_per_query=args.negatives_per_query,
        sampled_inbatch_negs=args.sampled_inbatch_negs,
        seed=args.seed,
        num_batches=args.num_batches,
        show_text=args.show_text,
        tokenizer_name=args.tokenizer,
        query_prompt=args.query_prompt,
        doc_prompt=args.doc_prompt,
        num_tokenized_samples=args.num_tokenized_samples,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
