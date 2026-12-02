"""Evaluate Vanilla vs Token Prepending (TP) on an external STS-style dataset.

Dataset input: a HuggingFace dataset (or a local CSV) with two sentence columns
and a numeric similarity score column.
Output: one CSV row appended to --results_file (Spearman x100).
"""
import argparse
import csv
import os
import sys

import torch
from scipy.stats import spearmanr
from tqdm import tqdm
from transformers import AutoTokenizer, set_seed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from senllm import LlamaForCausalLM, Qwen2ForCausalLM, Gemma2ForCausalLM  # noqa: E402

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
PROMPTS = {
    "prompteol": 'This sentence : {pst}"*sent 0*" means in one word:"',
    "cot": 'After thinking step by step , this sentence : {pst}"*sent 0*" means in one word:"',
}


def load_model(name, plan, tp_start, tp_exit, dtype):
    low = name.lower()
    if "llama" in low:
        cls = LlamaForCausalLM
    elif "qwen2" in low:
        cls = Qwen2ForCausalLM
    elif "gemma" in low:
        cls = Gemma2ForCausalLM
    else:
        raise ValueError(f"Unsupported model {name}")
    kw = dict(device_map="auto", torch_dtype=DTYPES[dtype],
              output_hidden_states=True, trust_remote_code=True)
    if torch.cuda.is_available() and torch.cuda.device_count() == 1:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 18:
            kw["max_memory"] = {0: f"{int(vram_gb - 2.5)}GiB", "cpu": "24GiB"}
    model = cls.from_pretrained(name, **kw)
    model.model.plan = plan
    model.model.tp_starting_index = tp_start
    model.model.tp_exiting_index = tp_exit
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token_id = 0  # same as evaluate.py
    tok.padding_side = "left"
    if plan == "tp":
        tok.add_tokens(["<PST>"])
        pst_id = tok.convert_tokens_to_ids("<PST>")
        if len(tok) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(tok))
        emb = model.get_input_embeddings()
        with torch.no_grad():
            emb.weight[pst_id] = torch.randn(emb.weight.shape[1], device=emb.weight.device)
        model.model.pst_token_id = pst_id
    model.eval()
    return model, tok


def clean(s):
    # same normalisation as evaluate.py batcher
    if len(s) > 0 and s[-1] not in '.?"\'':
        s += "."
    s = s.replace('"', "'")
    if len(s) > 0 and s[-1] == "?":
        s = s[:-1] + "."
    return s


@torch.no_grad()
def _encode_chunk(model, tok, texts, max_length, output_layer, device):
    try:
        enc = tok.batch_encode_plus(texts, return_tensors="pt", padding=True,
                                    max_length=max_length, truncation=True).to(device)
        hs = model.model(output_hidden_states=True, return_dict=True, use_cache=False, **enc).hidden_states
        return hs[output_layer][:, -1, :].float().cpu()
    except torch.cuda.OutOfMemoryError:
        if len(texts) <= 1:
            raise
        # Release tensors from the failed attempt before retrying outside the handler.
        enc = hs = None

    torch.cuda.empty_cache()
    mid = len(texts) // 2
    return torch.cat([
        _encode_chunk(model, tok, texts[:mid], max_length, output_layer, device),
        _encode_chunk(model, tok, texts[mid:], max_length, output_layer, device),
    ], dim=0)


@torch.no_grad()
def encode_sentences(model, tok, sentences, plan, prompt_method, output_layer,
                     batch_size=16, max_length=512, show_progress=True):
    template = PROMPTS[prompt_method].replace("{pst}", "<PST> " if plan == "tp" else "")
    device = next(model.parameters()).device
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    out = [None] * len(sentences)
    for i in tqdm(range(0, len(order), batch_size), disable=not show_progress, desc="encode"):
        idx = order[i:i + batch_size]
        texts = [template.replace("*sent 0*", clean(sentences[j])).strip() for j in idx]
        emb = _encode_chunk(model, tok, texts, max_length, output_layer, device)
        for j, e in zip(idx, emb):
            out[j] = e
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--plan", choices=["tp", "vanilla"], default="tp")
    ap.add_argument("--prompt_method", choices=list(PROMPTS), default="prompteol")
    ap.add_argument("--output_layer", type=int, default=-1)
    ap.add_argument("--tp_starting_index", type=int, default=1)
    ap.add_argument("--tp_exiting_index", type=int, default=7)
    ap.add_argument("--torch_dtype", choices=list(DTYPES), default="float16")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--dataset", required=True, help="HF dataset id or path to .csv")
    ap.add_argument("--subset", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sent1_col", default="sentence1")
    ap.add_argument("--sent2_col", default="sentence2")
    ap.add_argument("--score_col", default="score")
    ap.add_argument("--max_samples", type=int, default=0, help="0 = all")
    ap.add_argument("--results_file", default="results/external_results.csv")
    args = ap.parse_args()
    if args.max_length < 1:
        ap.error("--max_length must be positive")

    if args.dataset.endswith(".csv"):
        from datasets import load_dataset
        ds = load_dataset("csv", data_files=args.dataset)["train"]
    else:
        from datasets import load_dataset
        ds = load_dataset(args.dataset, args.subset, split=args.split)
    print("columns:", ds.column_names, "rows:", len(ds))
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    s1, s2, gold = ds[args.sent1_col], ds[args.sent2_col], [float(x) for x in ds[args.score_col]]

    set_seed(args.seed)
    model, tok = load_model(args.model_name_or_path, args.plan, args.tp_starting_index,
                            args.tp_exiting_index, args.torch_dtype)
    kw = dict(plan=args.plan, prompt_method=args.prompt_method,
              output_layer=args.output_layer, batch_size=args.batch_size, max_length=args.max_length)
    e1 = encode_sentences(model, tok, s1, **kw)
    e2 = encode_sentences(model, tok, s2, **kw)
    pred = torch.nn.functional.cosine_similarity(e1, e2).tolist()
    rho = spearmanr(pred, gold).correlation * 100
    print(f"Spearman x100 = {rho:.2f}")

    os.makedirs(os.path.dirname(args.results_file) or ".", exist_ok=True)
    header = ["model", "dataset", "subset", "split", "plan", "prompt", "output_layer",
              "tp_start", "tp_exit", "dtype", "n", "spearman_x100", "seed", "max_length"]
    with open(args.results_file, "a+", newline="") as f:
        f.seek(0)
        existing_header = next(csv.reader(f), None)
        if existing_header is not None and existing_header != header:
            ap.error(f"{args.results_file} has an incompatible CSV header. "
                     "Use --results_file with a new path.")
        f.seek(0, os.SEEK_END)
        w = csv.writer(f)
        if existing_header is None:
            w.writerow(header)
        w.writerow([args.model_name_or_path, args.dataset, args.subset, args.split, args.plan,
                    args.prompt_method, args.output_layer, args.tp_starting_index,
                    args.tp_exiting_index, args.torch_dtype, len(gold), f"{rho:.2f}",
                    args.seed, args.max_length])


if __name__ == "__main__":
    main()
