"""Run the pinned Qwen2 external evaluation and store resumable CSV results."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

if __package__:
    from .check_datasets import DATASETS, check_snapshot, load_pairs, pinned_file
else:
    from check_datasets import DATASETS, check_snapshot, load_pairs, pinned_file


ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2-7B"
MODEL_REVISION = TOKENIZER_REVISION = "453ed1575b739b5b03ce3758b23befdb0967f40e"
PST = "<PST>"
PST_INIT = "torch_cpu_generator_embedding_dtype_normal"
PROMPTS = {
    "prompteol": 'This sentence : {pst}"*sent 0*" means in one word:"',
    "cot": 'After thinking step by step , this sentence : {pst}"*sent 0*" means in one word:"',
}
MATRIX = (("vanilla", -1), ("vanilla", -2), ("tp", -1), ("tp", -2))
CONFIG_FIELDS = (
    "model", "model_revision", "tokenizer_revision", "dataset", "dataset_name", "subset", "split",
    "dataset_revision", "dataset_file", "score_col", "plan", "prompt", "output_layer", "tp_start",
    "tp_exit", "dtype", "seed", "pst_init", "max_length", "batch_size", "max_samples", "n",
    "sample_sha256", "git_commit", "code_sha256", "runtime", "device_map",
)
RESULT_FIELDS = ("run_id", *CONFIG_FIELDS, "spearman_x100")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", choices=[MODEL], default=MODEL)
    parser.add_argument("--dataset", required=True, choices=[*DATASETS, *(d[0] for d in DATASETS.values())])
    parser.add_argument("--subset")
    parser.add_argument("--split", choices=["test"], default="test")
    parser.add_argument("--sent1_col", choices=["sentence1"], default="sentence1")
    parser.add_argument("--sent2_col", choices=["sentence2"], default="sentence2")
    parser.add_argument("--score_col")
    parser.add_argument("--plan", choices=["vanilla", "tp"], default="tp")
    parser.add_argument("--output_layer", type=int, choices=[-2, -1], default=-1)
    parser.add_argument("--matrix", action="store_true", help="Evaluate both plans at both output layers")
    parser.add_argument("--prompt_method", choices=list(PROMPTS), default="cot")
    parser.add_argument("--tp_starting_index", type=int, default=1)
    parser.add_argument("--tp_exiting_index", type=int, default=6)
    parser.add_argument("--torch_dtype", choices=["float16"], default="float16")
    parser.add_argument("--seed", type=int, default=3407,
                        help="Random seed for model setup and PST initialization (default: %(default)s)")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_samples", type=int, default=0, help="First N pairs in pinned file order; 0 = all")
    parser.add_argument("--results_file", type=Path, default=Path("results/external_results.csv"))
    parser.add_argument("--resume", action="store_true", help="Skip configurations matching every recorded input")
    args = parser.parse_args(argv)
    args.dataset_name = next(name for name, data in DATASETS.items() if args.dataset in (name, data[0]))
    spec = DATASETS[args.dataset_name]
    if args.subset not in (None, spec[1]) or args.score_col not in (None, spec[4]):
        parser.error(f"{args.dataset_name} requires subset {spec[1]} and label column {spec[4]}")
    if args.max_samples == 1 or args.max_samples < 0 or min(args.batch_size, args.max_length) < 1:
        parser.error("max_samples must be 0 or at least 2, and batch_size and max_length must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if not 0 <= args.tp_starting_index < args.tp_exiting_index:
        parser.error("TP requires 0 <= tp_starting_index < tp_exiting_index")
    return args


def clean(text):
    # Same normalization as the reproduction batcher.
    if text and text[-1] not in '.?"\'':
        text += "."
    text = text.replace('"', "'")
    return text[:-1] + "." if text.endswith("?") else text


def prepare_inputs(tokenizer, sentences, prompt_method, max_length, pst_id):
    """Build both variants from the same source prefix and keep the full template."""
    template = PROMPTS[prompt_method]
    templates = {plan: template.replace("{pst}", PST + " " if plan == "tp" else "")
                 for plan in ("vanilla", "tp")}
    encoded = {plan: {} for plan in templates}
    truncated = 0

    def encode_pair(source):
        prompts = [pattern.replace("*sent 0*", source) for pattern in templates.values()]
        return tokenizer(prompts, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]

    def fits(ids):
        return max(map(len, ids)) <= max_length

    for original in dict.fromkeys(sentences):
        source = clean(original)
        ids = encode_pair(source)
        if not fits(ids):
            truncated += 1
            # Re-tokenize complete prompts to retain their normal BPE boundaries.
            ids = encode_pair("")
            if not fits(ids):
                raise ValueError(f"max_length={max_length} cannot hold the prompt with PST")
            low, high = 0, len(source)
            while low + 1 < high:
                mid = (low + high) // 2
                candidate = encode_pair(source[:mid])
                if fits(candidate):
                    low, ids = mid, candidate
                else:
                    high = mid
        vanilla, tp = ids
        if pst_id in vanilla or tp.count(pst_id) != 1:
            raise ValueError("Source text contains the reserved PST marker")
        for plan, tokens in zip(templates, ids):
            encoded[plan][original] = tokens
    print(f"Truncated {truncated}/{len(encoded['tp'])} unique prompts with a shared source prefix", flush=True)
    return encoded


def qwen_device_map(num_layers, start, exit_index, layers):
    split = num_layers // 2
    if not all(-num_layers - 1 <= layer <= num_layers for layer in layers):
        raise ValueError(f"Output layer outside the {num_layers + 1} hidden states")
    if not 0 <= start < exit_index <= split:
        raise ValueError(f"TP scope [{start}, {exit_index}) must be nonempty and on the embedding GPU (0..{split - 1})")
    return {"model.embed_tokens": 0, "model.rotary_emb": 0,
            **{f"model.layers.{i}": int(i >= split) for i in range(num_layers)},
            "model.norm": 1, "lm_head": 1}


def hardware():
    import torch

    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            data = torch.cuda.get_device_properties(i)
            gpus.append(dict(name=data.name, memory=data.total_memory, capability=[data.major, data.minor]))
    if len(gpus) != 2 or any("T4" not in gpu["name"].split() for gpu in gpus):
        raise RuntimeError(f"External evaluation requires two visible CUDA T4 GPUs, found {gpus}")
    return gpus


def load_model(config, device_map):
    from huggingface_hub import snapshot_download
    from transformers import Qwen2Config
    import torch

    # Allow direct execution from scripts/ as well as import in the Kaggle notebook.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from senllm import Qwen2ForCausalLM

    if not isinstance(config, Qwen2Config) or config.model_type != "qwen2":
        raise ValueError("Pinned configuration is not Qwen2")
    snapshot = check_snapshot(snapshot_download(
        MODEL, revision=MODEL_REVISION,
        allow_patterns=["config.json", "generation_config.json", "model*.safetensors", "model.safetensors.index.json"],
    ), MODEL_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(
        snapshot, config=config, torch_dtype=torch.float16, device_map=device_map,
        use_safetensors=True, local_files_only=True, attn_implementation="sdpa",
    ).eval()
    if model.hf_device_map != device_map:
        raise RuntimeError(f"Unexpected device map {model.hf_device_map}, expected {device_map}")
    for name, gpu in device_map.items():
        expected = torch.device("cuda", gpu)
        if any(param.device != expected for param in model.get_submodule(name).parameters()):
            raise RuntimeError(f"{name} parameters were not placed on {expected}")
    return model


def load_tokenizer():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snapshot = check_snapshot(snapshot_download(
        MODEL, revision=TOKENIZER_REVISION,
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"],
    ), TOKENIZER_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    if tokenizer.add_tokens([PST]) != 1:
        raise ValueError(f"Expected a new {PST} token in the pinned tokenizer")
    return tokenizer, tokenizer.convert_tokens_to_ids(PST)


def init_pst(model, pst_id, seed, tp_start, tp_exit):
    import torch

    weight = model.get_input_embeddings().weight
    if pst_id >= weight.shape[0]:
        raise ValueError("Pinned model lacks a reserved embedding row for PST")
    if any(next(model.model.layers[i].parameters()).device != weight.device for i in range(tp_start, tp_exit)):
        raise RuntimeError("PST and TP layers must be on the same GPU")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    row = torch.randn(weight.shape[1], generator=generator, dtype=weight.dtype, device="cpu")
    with torch.no_grad():
        weight[pst_id].copy_(row.to(device=weight.device))
    model.model.pst_token_id = pst_id
    model.model.tp_starting_index = tp_start
    model.model.tp_exiting_index = tp_exit
    print(f"PST id={pst_id}, embedding device={weight.device}, TP blocks=[{tp_start}, {tp_exit})", flush=True)


def _encode_chunk(model, sequences, output_layers, device):
    import torch

    try:
        with torch.inference_mode():
            width = max(map(len, sequences))
            input_ids = torch.tensor([[0] * (width - len(seq)) + seq for seq in sequences], device=device)
            mask = torch.tensor([[0] * (width - len(seq)) + [1] * len(seq) for seq in sequences], device=device)
            positions = (mask.cumsum(dim=-1) - 1).clamp_min_(0)
            hs = model.model(input_ids=input_ids, attention_mask=mask, position_ids=positions,
                             output_hidden_states=True, return_dict=True, use_cache=False).hidden_states
            return {layer: hs[layer][:, -1, :].float().cpu() for layer in output_layers}
    except torch.cuda.OutOfMemoryError:
        if len(sequences) <= 1:
            raise
        input_ids = mask = positions = hs = None

    # Leave the handler so failed forward frames can release their tensors.
    torch.cuda.empty_cache()
    mid = len(sequences) // 2
    print(f"CUDA OOM: splitting {len(sequences)} inputs into {mid} + {len(sequences) - mid}", flush=True)
    left = _encode_chunk(model, sequences[:mid], output_layers, device)
    right = _encode_chunk(model, sequences[mid:], output_layers, device)
    return {layer: torch.cat((left[layer], right[layer])) for layer in output_layers}


def encode_sentences(model, sequences, output_layers, batch_size):
    import torch
    from tqdm import tqdm

    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    device = model.get_input_embeddings().weight.device
    batches = {layer: [] for layer in output_layers}
    for i in tqdm(range(0, len(order), batch_size), desc=f"Encode {model.model.plan}"):
        batch = [sequences[idx] for idx in order[i:i + batch_size]]
        result = _encode_chunk(model, batch, output_layers, device)
        for layer, embedding in result.items():
            batches[layer].append(embedding)
    restore = sorted(range(len(order)), key=order.__getitem__)
    return {layer: torch.cat(batch)[restore] for layer, batch in batches.items()}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def code_identity():
    paths = [Path(__file__), ROOT / "scripts/check_datasets.py", *sorted((ROOT / "senllm").rglob("*.py"))]
    contents = {path.resolve().relative_to(ROOT).as_posix():
                hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for path in paths}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return commit, digest(contents)


def make_configs(args, info, pairs, combinations, device_map, gpus):
    import torch

    commit, code = code_identity()
    versions = {name: version(name) for name in (
        "torch", "transformers", "accelerate", "scipy", "numpy", "tokenizers", "huggingface-hub", "pyarrow",
    )}
    runtime = canonical(dict(packages=versions, python=platform.python_version(), cuda=torch.version.cuda,
                             cudnn=torch.backends.cudnn.version(), gpus=gpus))
    common = dict(model=MODEL, model_revision=MODEL_REVISION, tokenizer_revision=TOKENIZER_REVISION,
                  dataset=info["repo"], dataset_name=info["name"], subset=info["subset"], split=info["split"],
                  dataset_revision=info["revision"], dataset_file=info["file"], score_col=info["label"],
                  prompt=args.prompt_method, tp_start=args.tp_starting_index, tp_exit=args.tp_exiting_index,
                  dtype=args.torch_dtype, seed=args.seed, pst_init=PST_INIT, max_length=args.max_length,
                  batch_size=args.batch_size, max_samples=args.max_samples, n=len(pairs),
                  sample_sha256=digest(pairs), git_commit=commit, code_sha256=code,
                  runtime=runtime, device_map=canonical(device_map))
    return {(plan, layer): {key: str(value) for key, value in
                           dict(common, plan=plan, output_layer=layer).items()}
            for plan, layer in combinations}


def read_results(path):
    if not path.exists() or path.stat().st_size == 0:
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != list(RESULT_FIELDS):
            raise ValueError(f"{path} has an incompatible CSV header; choose a new --results_file")
        rows = {}
        for row in reader:
            if set(row) != set(RESULT_FIELDS) or not all(row.values()):
                raise ValueError(f"Incomplete CSV record on line {reader.line_num} in {path}")
            key = row["run_id"]
            expected = digest({k: row[k] for k in CONFIG_FIELDS})
            if key != expected or key in rows or not -100.000001 <= float(row["spearman_x100"]) <= 100.000001:
                raise ValueError(f"Invalid or duplicate CSV record on line {reader.line_num} in {path}")
            rows[key] = row
    return rows


def save_results(path, updates):
    from filelock import FileLock

    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        rows = read_results(path)
        rows.update((row["run_id"], row) for row in updates)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                             newline="", delete=False) as file:
                temp_path = Path(file.name)
                writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
                writer.writeheader()
                writer.writerows(rows.values())
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


def evaluate(args):
    from scipy.stats import spearmanr
    from transformers import AutoConfig, set_seed
    import torch

    existing = read_results(args.results_file)
    gpus = hardware()
    all_pairs, info = load_pairs(args.dataset_name)
    pairs = all_pairs[:args.max_samples] if args.max_samples else all_pairs
    s1, s2, gold = zip(*pairs)
    if len(set(gold)) < 2:
        raise ValueError("The selected sample must contain at least two distinct labels")

    config_file = pinned_file(MODEL, MODEL_REVISION, "config.json", repo_type="model")
    config = AutoConfig.from_pretrained(config_file.parent, local_files_only=True)
    if args.max_length > config.max_position_embeddings:
        raise ValueError(f"max_length exceeds Qwen2 limit of {config.max_position_embeddings}")
    combinations = MATRIX if args.matrix else ((args.plan, args.output_layer),)
    device_map = qwen_device_map(config.num_hidden_layers, args.tp_starting_index, args.tp_exiting_index,
                                 [layer for _, layer in combinations])
    configs = make_configs(args, info, pairs, combinations, device_map, gpus)
    run_ids = {key: digest(values) for key, values in configs.items()}
    ready = {key: existing[run_id] for key, run_id in run_ids.items() if args.resume and run_id in existing}
    for plan, layer in ready:
        print(f"{args.dataset_name} {plan} layer {layer}: reused {run_ids[plan, layer]}", flush=True)
    if len(ready) == len(combinations):
        return [ready[key] for key in combinations]

    tokenizer, pst_id = load_tokenizer()
    if pst_id >= config.vocab_size:
        raise ValueError(f"PST token {pst_id} exceeds the pinned vocabulary size {config.vocab_size}")
    inputs = prepare_inputs(tokenizer, (*s1, *s2), args.prompt_method, args.max_length, pst_id)
    print(f"{args.dataset_name}: {len(pairs)} pairs at {info['revision']}", flush=True)
    print(f"Model {MODEL}@{MODEL_REVISION}, tokenizer revision {TOKENIZER_REVISION}", flush=True)
    print(f"GPU devices {gpus}; requested device map {device_map}", flush=True)
    set_seed(args.seed)
    model = load_model(config, device_map)
    print(f"Verified device map {model.hf_device_map}", flush=True)
    for plan in ("vanilla", "tp"):
        layers = [layer for p, layer in combinations if p == plan and (p, layer) not in ready]
        if not layers:
            continue
        print(f"{args.dataset_name}: running {plan}, output layers {layers}", flush=True)
        model.model.plan = plan
        if plan == "tp":
            init_pst(model, pst_id, args.seed, args.tp_starting_index, args.tp_exiting_index)
        sentences = inputs[plan]
        e1 = encode_sentences(model, [sentences[s] for s in s1], layers, args.batch_size)
        e2 = encode_sentences(model, [sentences[s] for s in s2], layers, args.batch_size)
        updates = []
        for layer in layers:
            pred = torch.nn.functional.cosine_similarity(e1[layer], e2[layer]).tolist()
            rho = float(spearmanr(pred, gold).correlation) * 100
            if not math.isfinite(rho):
                raise ValueError(f"{args.dataset_name} {plan} layer {layer}: undefined Spearman")
            key = (plan, layer)
            row = dict(configs[key], run_id=run_ids[key], spearman_x100=repr(rho))
            print(f"{args.dataset_name} {plan} layer {layer}: Spearman x100 = {rho:.2f}", flush=True)
            updates.append(row)
            ready[key] = row
        save_results(args.results_file, updates)
    return [ready[key] for key in combinations]


def summarize(rows, dataset_names=tuple(DATASETS)):
    expected = {(name, plan, layer) for name in dataset_names for plan, layer in MATRIX}
    indexed = {(row["dataset_name"], row["plan"], int(row["output_layer"])): row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError(f"Incomplete or duplicate evaluation matrix; missing {sorted(expected - indexed.keys())}")
    summary = []
    shared = [field for field in CONFIG_FIELDS if field not in {"plan", "output_layer"}]
    for name in dataset_names:
        reference = indexed[name, "vanilla", -1]
        for _, layer in MATRIX[:2]:
            vanilla, tp = (indexed[name, plan, layer] for plan in ("vanilla", "tp"))
            if any(row[field] != reference[field] for row in (vanilla, tp) for field in shared):
                raise ValueError(f"Incompatible configurations for {name}")
            baseline, prepending = (float(row["spearman_x100"]) for row in (vanilla, tp))
            summary.append(dict(dataset=name, layer="Final-layer Embedding" if layer == -1 else
                                "Intermediate-layer Embedding", output_layer=layer, n=int(vanilla["n"]),
                                vanilla=baseline, tp=prepending, delta_tp_minus_vanilla=prepending - baseline))
    return summary


if __name__ == "__main__":
    evaluate(parse_args())
