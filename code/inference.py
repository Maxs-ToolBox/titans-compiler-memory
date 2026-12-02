import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import pandas as pd
import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM


_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import modeling_titans
from modeling_titans import inject_titans_memory, make_titans_cache


PROMPT_TEMPLATE = """; Unoptimized LLVM IR:
{input_ir}
; Optimized LLVM IR:
"""

_EXACT_INITS = {
    "self_attn.memory.lr_gate.bias":    -2.0,
    "self_attn.memory.decay_gate.bias": -2.0,
    "self_attn.q_norm.weight":           1.0,
    "self_attn.k_norm.weight":           1.0,
}

_MEMORY_KEY_MARKERS = (
    ".self_attn.memory.",
    ".self_attn.q_norm.",
    ".self_attn.k_norm.",
    ".self_attn.gate_proj.",
)


def _is_memory_key(key: str) -> bool:
    return any(m in key for m in _MEMORY_KEY_MARKERS)


@dataclass
class Args:
    arm: str = "titans"

    model_name: str = "Qwen/Qwen2.5-1.5B"
    memory_type: str = "neural"
    chunk_size: int = 1024
    n_mem_hidden_mult: int = 2
    memory_bptt_window: int = 2
    gate_init_bias: float = -4.0
    checkpoint_path: str = "/workspace/titans_fp32"

    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    max_seq_length: int = 8192
    max_new_tokens: int = 2048
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 50
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    batch_size: int = 8

    fallback_to_verify_on_zero_commits: bool = False
    verify: bool = False

    dataset_csv: str = "/workspace/data/test.csv"
    expect_rows: int = 8746
    num_examples: int = 0
    output_dir: str = "/workspace/eval"

    num_gpus: int = 1
    seed: int = 42
    debug_preview_chars: int = 300
    summarize: bool = True


def config_from_env() -> Args:
    a = Args()
    a.arm             = os.environ.get("ARM", a.arm)
    a.checkpoint_path = os.environ.get("CHECKPOINT", a.checkpoint_path)
    a.model_name      = os.environ.get("MODEL_NAME", a.model_name)
    a.dataset_csv     = os.environ.get("DATASET_CSV", a.dataset_csv)
    a.output_dir      = os.environ.get("OUTPUT_DIR", a.output_dir)
    a.dtype           = os.environ.get("DTYPE", a.dtype)
    a.attn_implementation = os.environ.get("ATTN_IMPL", a.attn_implementation)
    a.chunk_size      = int(os.environ.get("CHUNK_SIZE", a.chunk_size))
    a.max_new_tokens  = int(os.environ.get("MAX_NEW_TOKENS", a.max_new_tokens))
    a.batch_size      = int(os.environ.get("BATCH_SIZE", a.batch_size))
    a.num_examples    = int(os.environ.get("NUM_EXAMPLES", a.num_examples))
    a.num_gpus        = int(os.environ.get("NUM_GPUS", a.num_gpus))
    a.expect_rows     = int(os.environ.get("EXPECT_ROWS", a.expect_rows))
    a.repetition_penalty = float(os.environ.get("REPETITION_PENALTY", a.repetition_penalty))
    a.fallback_to_verify_on_zero_commits = bool(int(
        os.environ.get("ZERO_COMMIT_FALLBACK", int(a.fallback_to_verify_on_zero_commits))))
    a.verify          = bool(int(os.environ.get("VERIFY", int(a.verify))))
    a.summarize       = bool(int(os.environ.get("SUMMARIZE", int(a.summarize))))
    if a.arm not in ("baseline", "titans"):
        raise ValueError(f"ARM must be baseline|titans, got {a.arm!r}")
    return a


_FINGERPRINT_FIELDS = (
    "model_name", "memory_type", "chunk_size", "n_mem_hidden_mult",
    "memory_bptt_window", "dtype", "attn_implementation", "max_seq_length",
    "max_new_tokens", "do_sample", "temperature", "top_p", "top_k", "repetition_penalty",
    "no_repeat_ngram_size", "batch_size", "fallback_to_verify_on_zero_commits",
    "verify", "seed",
)


def comparability_fingerprint(args: Args, dataset_sha: str) -> Dict:
    payload = {f: getattr(args, f) for f in _FINGERPRINT_FIELDS}
    payload["prompt_template"] = PROMPT_TEMPLATE
    payload["dataset_sha256"] = dataset_sha
    payload["padding_side"] = "left"
    blob = json.dumps(payload, sort_keys=True).encode()
    return {"fields": payload, "sha256": hashlib.sha256(blob).hexdigest()[:16]}


def sha256_file(path: str, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def checkpoint_digest(path: str) -> Dict[str, str]:
    if os.path.isfile(path):
        return {os.path.basename(path): sha256_file(path)}
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"CHECKPOINT path does not exist: {path!r}. Set CHECKPOINT to the "
            f"Trainer output dir (or a checkpoint-<step> subdir inside it)."
        )
    out = {}
    for name in sorted(os.listdir(path)):
        if name.endswith(".safetensors") or name.endswith(".bin"):
            out[name] = sha256_file(os.path.join(path, name))
    if not out:
        subs = sorted((e for e in os.listdir(path)
                       if e.startswith("checkpoint-") and os.path.isdir(os.path.join(path, e))),
                      key=lambda e: int(e.rsplit("-", 1)[-1]) if e.rsplit("-", 1)[-1].isdigit() else -1)
        hint = (f" Training may still be running: point CHECKPOINT at the latest "
                f"step dir instead, e.g. {os.path.join(path, subs[-1])!r}.") if subs else ""
        raise FileNotFoundError(
            f"No weight files (*.safetensors / *.bin) directly under {path!r}.{hint}"
        )
    return out


def assert_modeling_titans_is_the_training_one() -> None:
    got = os.path.dirname(os.path.abspath(modeling_titans.__file__))
    if got != _HERE:
        raise RuntimeError(
            f"modeling_titans resolved to {modeling_titans.__file__!r}, not the "
            f"copy beside this script in {_HERE!r}. That is a DIFFERENT "
            f"architecture -- the checkpoints were trained against the sibling file."
        )
    probe = modeling_titans.NeuralMemory(head_dim=4, num_heads=1, chunk_size=8, hidden_mult=2)
    lr = float(probe.lr_gate.bias.detach().flatten()[0])
    dc = float(probe.decay_gate.bias.detach().flatten()[0])
    if (lr, dc) != (-2.0, -2.0):
        raise RuntimeError(
            f"modeling_titans has lr_gate/decay_gate init ({lr}, {dc}), expected "
            f"(-2.0, -2.0). (-4.5, -7.5) is the project-root per-token-rule file, "
            f"which is NOT what these checkpoints were trained with."
        )
    if hasattr(modeling_titans.LizaMemoryLayer("neural", 8), "commit_count"):
        raise RuntimeError(
            "LizaMemoryLayer has `commit_count`, which only the project-root "
            "modeling_titans.py defines -- wrong architecture file."
        )
    print(f"[guard] modeling_titans OK: {modeling_titans.__file__}")
    print(f"[guard]   lr_gate/decay_gate init = ({lr}, {dc}) -- the training file")


def assert_titans_weights_loaded(model, state_dict, missing, unexpected) -> None:
    ck_mem = [k for k in state_dict if _is_memory_key(k)]
    if not ck_mem:
        raise RuntimeError(
            "FAIL: the checkpoint contains NO memory tensors (no self_attn.memory./"
            "q_norm/k_norm/gate_proj keys). This is a baseline checkpoint, or it was "
            "saved from a model inject_titans_memory never ran on."
        )
    mem_missing = [n for n in missing if _is_memory_key(n)]
    if mem_missing:
        raise RuntimeError(
            f"FAIL: {len(mem_missing)} memory params had no checkpoint entry and are "
            f"still at init, e.g. {mem_missing[:5]}. memory_type/chunk_size/"
            f"n_mem_hidden_mult here do not match what trained this checkpoint."
        )
    if unexpected:
        raise RuntimeError(
            f"FAIL: {len(unexpected)} checkpoint tensors went unused, e.g. "
            f"{unexpected[:5]}. The injected skeleton does not match the checkpoint."
        )

    print(f"[guard] checkpoint carries {len(ck_mem)} memory tensors; all matched.")

    sd = model.state_dict()
    n_layers = model.config.num_hidden_layers
    print(f"[guard] {'tensor':<34} {'init':>6} {'max|drift|':>12}  verdict")
    all_frozen = True
    for suffix, init in _EXACT_INITS.items():
        drifts = []
        for i in range(n_layers):
            t = sd.get(f"model.layers.{i}.{suffix}")
            if t is not None:
                drifts.append((t.float() - init).abs().max().item())
        if not drifts:
            raise RuntimeError(f"FAIL: {suffix} absent from the loaded model entirely.")
        mx = max(drifts)
        frozen = (mx == 0.0)
        all_frozen &= frozen
        print(f"[guard] {suffix:<34} {init:>6.1f} {mx:>12.3e}  "
              f"{'FROZEN' if frozen else 'ok'}")
    if all_frozen:
        raise RuntimeError(
            "FAIL: every exact-init memory tensor is BIT-IDENTICAL to its init "
            "across all layers. Either the memory tensors were silently dropped at "
            "load, or this checkpoint hit the bf16 update-underflow bug and its "
            "memory module never trained. Either way the run is not measuring "
            "the architecture. (Cross-check with check_memory_trained.py.)"
        )
    print("[guard] memory tensors loaded and non-default -- inject-then-load confirmed.")


def assert_baseline_is_clean(model, state_dict, missing, unexpected) -> None:
    ck_mem = [k for k in state_dict if _is_memory_key(k)]
    if ck_mem:
        raise RuntimeError(
            f"FAIL: ARM=baseline but the checkpoint contains {len(ck_mem)} memory "
            f"tensors, e.g. {ck_mem[:3]}. This is a Titans checkpoint."
        )

    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    allowed_missing = {"lm_head.weight"} if tied else set()
    real_missing = [k for k in missing if k not in allowed_missing]

    if tied:
        lm = model.get_output_embeddings().weight
        emb = model.get_input_embeddings().weight
        if lm.data_ptr() != emb.data_ptr():
            raise RuntimeError(
                "FAIL: tie_word_embeddings=True but lm_head.weight and "
                "embed_tokens.weight do NOT share storage. lm_head is therefore "
                "still holding pretrained base weights while the embedding was "
                "fine-tuned. Generation would be silently wrong."
            )
        print("[guard] lm_head is tied to embed_tokens (shared storage verified); "
              "its absence from the checkpoint is expected.")

    if real_missing or unexpected:
        raise RuntimeError(
            f"FAIL: baseline checkpoint did not match the model exactly "
            f"({len(real_missing)} missing, {len(unexpected)} unexpected). "
            f"missing e.g. {real_missing[:3]}, unexpected e.g. {unexpected[:3]}"
        )
    print("[guard] baseline checkpoint is plain Qwen2 and matched exactly.")


def _load_checkpoint_state_dict(path: str) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    if os.path.isfile(path):
        return load_file(path) if path.endswith(".safetensors") \
            else torch.load(path, map_location="cpu")

    single_st = os.path.join(path, "model.safetensors")
    if os.path.isfile(single_st):
        return load_file(single_st)

    index_st = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index_st):
        with open(index_st) as f:
            weight_map = json.load(f)["weight_map"]
        shard_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        state_dict = {}
        for key, shard_name in weight_map.items():
            if shard_name not in shard_cache:
                shard_cache[shard_name] = load_file(os.path.join(path, shard_name))
            state_dict[key] = shard_cache[shard_name][key]
        return state_dict

    single_bin = os.path.join(path, "pytorch_model.bin")
    if os.path.isfile(single_bin):
        return torch.load(single_bin, map_location="cpu")

    index_bin = os.path.join(path, "pytorch_model.bin.index.json")
    if os.path.isfile(index_bin):
        with open(index_bin) as f:
            weight_map = json.load(f)["weight_map"]
        shard_cache = {}
        state_dict = {}
        for key, shard_name in weight_map.items():
            if shard_name not in shard_cache:
                shard_cache[shard_name] = torch.load(
                    os.path.join(path, shard_name), map_location="cpu")
            state_dict[key] = shard_cache[shard_name][key]
        return state_dict

    raise FileNotFoundError(
        f"No recognised checkpoint weights under {path!r}. If training is still "
        f"running, point CHECKPOINT at the latest checkpoint-<step> subdir."
    )


def load_model(args: Args, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = getattr(torch, args.dtype)
    if device.type != "cuda" and dtype is torch.bfloat16:
        dtype = torch.float32

    print(f"Loading base model: {args.model_name} ({dtype}, attn={args.attn_implementation})")
    model = Qwen2ForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        attn_implementation=args.attn_implementation,
    )

    if args.arm == "titans":
        model = inject_titans_memory(
            model,
            memory_type=args.memory_type,
            chunk_size=args.chunk_size,
            n_mem_hidden_mult=args.n_mem_hidden_mult,
            memory_bptt_window=args.memory_bptt_window,
            gate_init_bias=args.gate_init_bias,
        )

    print(f"Loading fine-tuned weights from: {args.checkpoint_path}")
    state_dict = _load_checkpoint_state_dict(args.checkpoint_path)
    print(f"  checkpoint has {len(state_dict)} tensors; "
          f"model has {len(model.state_dict())}")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if args.arm == "titans":
        assert_titans_weights_loaded(model, state_dict, missing, unexpected)
    else:
        assert_baseline_is_clean(model, state_dict, missing, unexpected)

    gc = model.generation_config
    gc.do_sample = args.do_sample
    gc.temperature = args.temperature
    gc.top_p = args.top_p
    gc.top_k = args.top_k
    gc.repetition_penalty = args.repetition_penalty
    gc.no_repeat_ngram_size = args.no_repeat_ngram_size
    gc.num_beams = 1
    gc.num_return_sequences = 1
    gc.eos_token_id = tokenizer.eos_token_id
    gc.pad_token_id = tokenizer.pad_token_id

    model.to(device)
    model.eval()
    return model, tokenizer


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum_probs = probs.cumsum(dim=-1)
    remove = (cum_probs - probs) > top_p
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)


def _sample_next_token(logits, do_sample: bool, temperature: float, top_p: float):
    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / max(temperature, 1e-5)
    if top_p < 1.0:
        logits = _top_p_filter(logits, top_p)
    return torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)


@torch.no_grad()
def generate_titans_reference(
    model, tokenizer, input_ids, max_new_tokens, max_seq_length,
    attention_mask=None, do_sample=False, temperature=1.0, top_p=1.0,
) -> torch.Tensor:
    eos_id = tokenizer.eos_token_id
    B = input_ids.shape[0]
    generated = input_ids
    mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
    finished = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
    for _ in range(max_new_tokens):
        if generated.shape[1] >= max_seq_length or finished.all():
            break
        logits = model(input_ids=generated, attention_mask=mask, use_cache=False).logits
        nxt = _sample_next_token(logits[:, -1, :], do_sample, temperature, top_p)
        nxt = torch.where(finished.unsqueeze(-1), torch.full_like(nxt, eos_id), nxt)
        generated = torch.cat([generated, nxt], dim=1)
        mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
        finished = finished | (nxt.squeeze(-1) == eos_id)
    return generated


@torch.no_grad()
def generate_incremental(
    model, tokenizer, input_ids, max_new_tokens, max_seq_length, is_titans,
    attention_mask=None, do_sample=False, temperature=1.0, top_p=1.0,
    repetition_penalty=1.0, no_repeat_ngram_size=0,
):
    cache = make_titans_cache(model) if is_titans else None
    budget = max(0, min(max_new_tokens, max_seq_length - input_ids.shape[1]))
    gen_kwargs = dict(
        input_ids=input_ids,
        max_new_tokens=budget,
        use_cache=True,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if attention_mask is not None:
        gen_kwargs["attention_mask"] = attention_mask
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    if repetition_penalty and repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty
    if no_repeat_ngram_size and no_repeat_ngram_size > 0:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
    if cache is not None:
        gen_kwargs["past_key_values"] = cache
    return model.generate(**gen_kwargs), cache


def _memory_commits(cache, chunk_size: int) -> Optional[int]:
    if cache is None:
        return None
    return int(getattr(cache.layers[0], "total_tokens_seen", 0)) // chunk_size


def run_batch(args: Args, model, tokenizer, device, input_irs: List[str]):
    prompts = [PROMPT_TEMPLATE.format(input_ir=ir.strip()) for ir in input_irs]
    encoded = tokenizer(prompts, add_special_tokens=False, return_tensors="pt", padding=True)
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device)

    if input_ids.shape[1] >= args.max_seq_length:
        raise ValueError(
            f"Prompt alone is {input_ids.shape[1]} tokens (after padding) >= "
            f"max_seq_length ({args.max_seq_length}); nothing left to generate."
        )

    is_titans = (args.arm == "titans")
    used_fallback = False
    commits = None

    if args.verify and is_titans:
        out_ids = generate_titans_reference(
            model, tokenizer, input_ids,
            max_new_tokens=args.max_new_tokens, max_seq_length=args.max_seq_length,
            attention_mask=attention_mask, do_sample=args.do_sample,
            temperature=args.temperature, top_p=args.top_p,
        )
    else:
        out_ids, cache = generate_incremental(
            model, tokenizer, input_ids,
            max_new_tokens=args.max_new_tokens, max_seq_length=args.max_seq_length,
            is_titans=is_titans, attention_mask=attention_mask,
            do_sample=args.do_sample, temperature=args.temperature, top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        commits = _memory_commits(cache, args.chunk_size)
        if is_titans and args.fallback_to_verify_on_zero_commits and commits == 0:
            print(f"  WARNING: 0 memory commits for this batch of {len(input_irs)} "
                  f"(chunk_size={args.chunk_size} > total sequence length) -- "
                  f"falling back to the O(N^2) reference path")
            used_fallback = True
            out_ids = generate_titans_reference(
                model, tokenizer, input_ids,
                max_new_tokens=args.max_new_tokens, max_seq_length=args.max_seq_length,
                attention_mask=attention_mask, do_sample=args.do_sample,
                temperature=args.temperature, top_p=args.top_p,
            )

    prompt_len = input_ids.shape[1]
    gen_ids = out_ids[:, prompt_len:]
    eos_id = tokenizer.eos_token_id
    texts, stats = [], []
    for i in range(len(input_irs)):
        row = gen_ids[i]
        texts.append(tokenizer.decode(row, skip_special_tokens=True))
        hits = (row == eos_id).nonzero()
        if len(hits):
            stats.append((int(hits[0].item()), True, used_fallback, commits))
        else:
            stats.append((int(row.shape[0]), False, used_fallback, commits))
    return texts, stats


def _shard_output_path(output_path: str, shard_index: int, num_shards: int) -> str:
    if num_shards <= 1:
        return output_path
    root, ext = os.path.splitext(output_path)
    return f"{root}.shard{shard_index}{ext}"


def _existing_outputs(output_path: str) -> List[str]:
    found = [output_path] if os.path.isfile(output_path) else []
    root, ext = os.path.splitext(output_path)
    d = os.path.dirname(output_path) or "."
    base = os.path.basename(root)
    if os.path.isdir(d):
        for name in sorted(os.listdir(d)):
            if name.startswith(base + ".shard") and name.endswith(ext):
                found.append(os.path.join(d, name))
    return found


def assert_resume_is_compatible(output_path: str, fp: Dict, args: Args) -> None:
    existing = _existing_outputs(output_path)
    existing = [p for p in existing if os.path.getsize(p) > 0]
    if not existing:
        return

    forced = os.environ.get("FORCE_RESUME", "0") == "1"
    mpath = os.path.splitext(output_path)[0] + ".manifest.json"

    def bail(msg: str) -> None:
        if forced:
            print(f"[resume] WARNING (FORCE_RESUME=1, continuing anyway): {msg}")
            return
        raise RuntimeError(
            f"{msg}\n"
            f"    Existing output: {', '.join(existing)}\n"
            f"    Use a fresh OUTPUT_DIR, delete the CSV(s), or set FORCE_RESUME=1 "
            f"if you really mean to append to them."
        )

    if not os.path.isfile(mpath):
        bail(f"FAIL: output CSV(s) already exist at {output_path!r} but there is no "
             f"manifest beside them, so the settings that produced those rows "
             f"cannot be verified against this run's.")
        return

    try:
        with open(mpath) as f:
            prev = json.load(f)
    except Exception as e:
        bail(f"FAIL: existing manifest {mpath!r} is unreadable ({e}), so previous "
             f"rows cannot be verified.")
        return

    prev_fp = prev.get("comparability_fingerprint")
    if prev_fp == fp["sha256"]:
        n = sum(1 for p in existing for _ in open(p, encoding="utf-8", errors="replace")) - len(existing)
        print(f"[resume] existing output matches fingerprint {prev_fp} "
              f"(~{n:,} rows); safe to resume.")
        return

    prev_fields = prev.get("comparability_fields", {})
    changed = [(k, prev_fields.get(k, "<absent>"), v)
               for k, v in fp["fields"].items() if prev_fields.get(k, "<absent>") != v]
    detail = "\n".join(f"      {k}: {was!r} -> {now!r}" for k, was, now in changed) \
        or "      (fields identical; fingerprint scheme itself changed)"
    bail(
        f"FAIL: refusing to resume -- the existing rows were decoded under a "
        f"different config.\n"
        f"    existing fingerprint {prev_fp}\n"
        f"    this run             {fp['sha256']}\n"
        f"    changed:\n{detail}"
    )


def _load_done_ids(output_path: str) -> set:
    if not os.path.isfile(output_path):
        return set()
    try:
        prev = pd.read_csv(output_path)
    except Exception as e:
        print(f"WARNING: couldn't read {output_path} for resume ({e}); starting fresh")
        return set()
    ok = prev["model_error"].fillna("").astype(str).eq("")
    return set(prev.loc[ok, "id"].tolist())


def run_split(args: Args, model, tokenizer, device, csv_path: str, output_path: str,
              shard_index: int = 0, num_shards: int = 1) -> Dict:
    t_split = time.time()
    df = pd.read_csv(csv_path).dropna(subset=["input_ir"])
    if "id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "id"})
    if args.expect_rows and len(df) != args.expect_rows:
        raise RuntimeError(
            f"{csv_path} has {len(df):,} rows, expected {args.expect_rows:,} "
            f"(the canonical test corpus). Wrong corpus? Set "
            f"EXPECT_ROWS=0 to override deliberately."
        )
    if args.num_examples:
        df = df.head(args.num_examples)
    if num_shards > 1:
        df = df.iloc[shard_index::num_shards]

    my_out = _shard_output_path(output_path, shard_index, num_shards)
    tag = args.arm if num_shards <= 1 else f"{args.arm} shard {shard_index}/{num_shards}"
    print(f"\n=== {tag}: {csv_path} -> {my_out} ===")

    n_requested = len(df)
    done = _load_done_ids(my_out)
    n_skipped = 0
    if done:
        df = df[~df["id"].isin(done)]
        n_skipped = n_requested - len(df)
        print(f"[{tag}] resuming: {len(done)} done, {n_skipped} skipped, "
              f"{len(df)} remaining")
    if len(df) == 0:
        print(f"\n{'!' * 70}")
        print(f"[{tag}] NOTHING GENERATED -- all {n_requested} requested rows were "
              f"already complete in\n         {my_out}")
        print(f"         This run did NO work. If you are benchmarking, use a fresh "
              f"OUTPUT_DIR;\n         any wall time measured here is startup only.")
        print(f"{'!' * 70}\n")
        return {"rows_requested": n_requested, "rows_skipped_resume": n_skipped,
                "rows_generated": 0, "generate_seconds": 0.0,
                "wall_seconds": round(time.time() - t_split, 1), "did_work": False}

    df = df.assign(_n=df["input_ir"].str.len()).sort_values("_n").drop(columns="_n")

    os.makedirs(os.path.dirname(my_out) or ".", exist_ok=True)
    write_header = not os.path.isfile(my_out)
    bs = max(1, args.batch_size)
    n_generated = 0
    gen_seconds = 0.0

    for start in range(0, len(df), bs):
        bdf = df.iloc[start:start + bs]
        input_irs = bdf["input_ir"].tolist()
        label_irs = bdf["label_ir"].tolist() if "label_ir" in bdf.columns else [None] * len(input_irs)
        ids = bdf["id"].tolist()

        t0 = time.time()
        outputs, err, stats = [""] * len(input_irs), "", []
        try:
            outputs, stats = run_batch(args, model, tokenizer, device, input_irs)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        dt = time.time() - t0
        gen_seconds += dt
        if not err:
            n_generated += len(input_irs)

        print(f"[{tag}] rows {start}-{start + len(input_irs)}/{len(df)} "
              f"{'OK' if not err else 'ERROR'} ({dt:.1f}s)")
        if args.debug_preview_chars and not err:
            print("  gen tokens/row: ["
                  + ", ".join(f"{n}" + ("" if fin else " NO-EOS") for n, fin, *_ in stats)
                  + "]" + (f"  commits={stats[0][3]}" if stats[0][3] is not None else "")
                  + ("  [verify fallback]" if stats[0][2] else ""))
            cut = args.debug_preview_chars
            first = outputs[0]
            more = "" if len(first) <= cut else f"\n  ... [+{len(first) - cut:,} more chars]"
            print(f"  [id {ids[0]}] {first[:cut]}{more}")

        rows = [{
            "id": ids[j],
            "input_ir": input_irs[j],
            "label_ir": label_irs[j],
            "prompt": PROMPT_TEMPLATE.format(input_ir=input_irs[j].strip()),
            "model_output": outputs[j] if not err else "",
            "model_error": err,
            "finished_by_eos": stats[j][1] if not err else None,
            "gen_tokens": stats[j][0] if not err else None,
            "memory_commits": stats[j][3] if not err else None,
            "used_verify_fallback": stats[j][2] if not err else None,
        } for j in range(len(input_irs))]

        pd.DataFrame(rows).to_csv(my_out, mode="a", header=write_header, index=False)
        write_header = False

    final = pd.read_csv(my_out).drop_duplicates(subset="id", keep="last")
    final.sort_values("id", kind="stable").to_csv(my_out, index=False)

    stats = {
        "rows_requested": n_requested,
        "rows_skipped_resume": n_skipped,
        "rows_generated": n_generated,
        "generate_seconds": round(gen_seconds, 1),
        "wall_seconds": round(time.time() - t_split, 1),
        "rows_per_second": round(n_generated / gen_seconds, 3) if gen_seconds else None,
        "batch_size": bs,
        "did_work": n_generated > 0,
    }
    print(f"[{tag}] done -> {my_out}")
    print(f"[{tag}] generated {n_generated:,} rows in {gen_seconds:.1f}s "
          f"({stats['rows_per_second']} rows/s at batch_size={bs}); "
          f"{n_skipped:,} skipped by resume")
    if n_skipped:
        print(f"[{tag}] NOTE: {n_skipped:,} rows came from a previous run -- "
              f"rows/s above covers only what THIS run decoded.")
    return stats


def summarize(args: Args, tokenizer, output_path: str) -> Dict:
    df = pd.read_csv(output_path)
    ok = df[df["model_error"].fillna("").astype(str).eq("")].copy()
    if len(ok) == 0:
        print("summary: no successful rows")
        return {}

    out = ok["model_output"].fillna("").astype(str)
    lab = ok["label_ir"].fillna("").astype(str)

    def unwrap(s: str) -> str:
        s = s.strip()
        if s.startswith("<answer>"):
            s = s[len("<answer>"):]
        i = s.find("</answer>")
        if i != -1:
            s = s[:i]
        return s.strip()

    stripped = out.map(unwrap)
    exact = (stripped.values == lab.map(str.strip).values)

    eos_rate = ok["finished_by_eos"].fillna(False).astype(bool).mean()
    tag_rate = out.str.contains("</answer>", regex=False).mean()

    lab_tok = [len(x) for x in tokenizer(lab.tolist(), add_special_tokens=False)["input_ids"]]
    ratios = [g / t if t else float("nan")
              for g, t in zip(ok["gen_tokens"].fillna(0).tolist(), lab_tok)]
    ratios = pd.Series(ratios).dropna()

    zero_commit = None
    if "memory_commits" in ok and ok["memory_commits"].notna().any():
        zc = ok["memory_commits"].fillna(-1)
        zero_commit = float((zc == 0).mean())

    s = {
        "rows_scored": int(len(ok)),
        "rows_errored": int(len(df) - len(ok)),
        "eos_termination_rate": round(float(eos_rate), 4),
        "answer_tag_rate": round(float(tag_rate), 4),
        "median_out_over_label_tokens": round(float(ratios.median()), 4),
        "p90_out_over_label_tokens": round(float(ratios.quantile(0.9)), 4),
        "exact_match": round(float(exact.mean()), 4),
    }
    if zero_commit is not None:
        s["zero_commit_row_rate"] = round(zero_commit, 4)

    print("\n" + "=" * 62)
    print(f"SUMMARY  arm={args.arm}  {output_path}")
    for k, v in s.items():
        print(f"  {k:<32} {v}")
    print("  (exact_match is indicative -- <answer> stripped, whitespace-trimmed;")
    print("   the Alive2 / official scorers are the real number.)")
    print("=" * 62)
    return s


def _launch_multi_gpu(args: Args, output_path: str) -> None:
    n = args.num_gpus
    available = torch.cuda.device_count()
    if available and n > available:
        raise ValueError(f"NUM_GPUS={n} but only {available} CUDA device(s) visible.")
    print(f"Launching {n} worker process(es), one per GPU ...")

    procs = []
    for i in range(n):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(i)
        env["TITANS_SHARD_INDEX"] = str(i)
        env["TITANS_NUM_SHARDS"] = str(n)
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__)], env=env))

    codes = [p.wait() for p in procs]
    failed = [i for i, c in enumerate(codes) if c != 0]
    if failed:
        raise RuntimeError(
            f"worker shard(s) {failed} failed (exit codes {codes}); re-running "
            f"auto-resumes completed rows in each shard file.")

    shards = [_shard_output_path(output_path, i, n) for i in range(n)]
    existing = [p for p in shards if os.path.isfile(p)]
    merged = pd.concat([pd.read_csv(p) for p in existing], ignore_index=True)
    merged = merged.drop_duplicates(subset="id", keep="last")
    merged.sort_values("id", kind="stable").reset_index(drop=True).to_csv(output_path, index=False)
    print(f"  merged {len(existing)} shard(s) -> {output_path} ({len(merged)} rows)")


def main() -> None:
    args = config_from_env()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.arm == "titans":
        assert_modeling_titans_is_the_training_one()

    split = os.path.splitext(os.path.basename(args.dataset_csv))[0]
    output_path = os.path.join(args.output_dir, f"{args.arm}_{split}_outputs.csv")

    shard_index = int(os.environ.get("TITANS_SHARD_INDEX", "0"))
    num_shards = int(os.environ.get("TITANS_NUM_SHARDS", "1"))

    manifest = None
    mpath = os.path.splitext(output_path)[0] + ".manifest.json"
    if num_shards == 1:
        os.makedirs(args.output_dir, exist_ok=True)
        print("Hashing dataset and checkpoint ...")
        ds_sha = sha256_file(args.dataset_csv)
        fp = comparability_fingerprint(args, ds_sha)
        assert_resume_is_compatible(output_path, fp, args)
        manifest = {
            "arm": args.arm,
            "checkpoint_path": args.checkpoint_path,
            "checkpoint_sha256": checkpoint_digest(args.checkpoint_path),
            "dataset_csv": args.dataset_csv,
            "dataset_sha256": ds_sha,
            "output_csv": output_path,
            "num_examples": args.num_examples,
            "comparability_fingerprint": fp["sha256"],
            "comparability_fields": fp["fields"],
            "modeling_titans": modeling_titans.__file__ if args.arm == "titans" else None,
            "versions": {
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
                "pandas": pd.__version__,
            },
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with open(mpath, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"\n[comparability] fingerprint = {fp['sha256']}")
        print(f"[comparability] BOTH arms must print this same value.")
        print(f"[comparability] manifest -> {mpath}\n")

    if args.num_gpus > 1 and num_shards == 1:
        t0 = time.time()
        _launch_multi_gpu(args, output_path)
        _record_generation_stats(mpath, manifest,
                                 {"mode": "multi_gpu", "num_gpus": args.num_gpus,
                                  "wall_seconds": round(time.time() - t0, 1)})
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" (shard {shard_index}/{num_shards})" if num_shards > 1 else ""))

    model, tokenizer = load_model(args, device)
    stats = run_split(args, model, tokenizer, device, args.dataset_csv, output_path,
                      shard_index=shard_index, num_shards=num_shards)

    if num_shards == 1:
        _record_generation_stats(mpath, manifest, stats)

    if args.summarize and num_shards == 1:
        summarize(args, tokenizer, output_path)


def _record_generation_stats(mpath: str, manifest: Optional[Dict], stats: Dict) -> None:
    if manifest is None or not os.path.isfile(mpath):
        return
    try:
        with open(mpath) as f:
            m = json.load(f)
    except Exception:
        m = manifest
    m["generation"] = stats
    m["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(mpath, "w") as f:
        json.dump(m, f, indent=2)


if __name__ == "__main__":
    main()
