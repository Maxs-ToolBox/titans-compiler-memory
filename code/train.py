import os
from dataclasses import dataclass
from typing import List, Dict

import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    Qwen2ForCausalLM,
    TrainingArguments,
    Trainer,
)

from transformers.trainer_utils import get_last_checkpoint

from modeling_titans import inject_titans_memory


PROMPT_TEMPLATE = """; Unoptimized LLVM IR:
{input_ir}
; Optimized LLVM IR:
"""

@dataclass
class Args:
    model_type: str = "titans"

    target_format: str = "answer_tags"

    memory_type: str = "neural"
    n_mem_hidden_mult: int = 2
    memory_bptt_window: int = 2
    delta_backend: str = "chunked"
    dataset_path: str = "/workspace/dataset"
    train_csv: str = "train.csv"
    output_dir: str = "/workspace/titans_out_fp32"
    model_name: str = "Qwen/Qwen2.5-1.5B"
    max_seq_length: int = 8192
    num_epochs: int = 1
    batch_size: int = 1
    grad_accum: int = 4
    learning_rate: float = 4e-5
    expect_effective_batch: int = 4
    gate_init_bias: float = -4.0
    memory_lr_mult: float = 1.0

    chunk_size: int = 1024
    seed: int = 42

    max_steps: int = 0


def config_from_env() -> Args:
    a = Args()
    a.model_type    = os.environ.get("MODEL_TYPE",    a.model_type)
    a.target_format = os.environ.get("TARGET_FORMAT", a.target_format)
    a.dataset_path  = os.environ.get("DATASET_PATH",  a.dataset_path)
    a.train_csv     = os.environ.get("TRAIN_CSV",     a.train_csv)
    a.output_dir    = os.environ.get("OUTPUT_DIR",    a.output_dir)
    a.model_name    = os.environ.get("MODEL_NAME",    a.model_name)
    a.max_steps     = int(os.environ.get("MAX_STEPS", a.max_steps))
    a.batch_size    = int(os.environ.get("BATCH_SIZE", a.batch_size))
    a.grad_accum    = int(os.environ.get("GRAD_ACCUM", a.grad_accum))
    a.learning_rate = float(os.environ.get("LEARNING_RATE", a.learning_rate))
    a.gate_init_bias = float(os.environ.get("GATE_INIT_BIAS", a.gate_init_bias))
    a.memory_lr_mult = float(os.environ.get("MEMORY_LR_MULT", a.memory_lr_mult))
    a.expect_effective_batch = int(
        os.environ.get("EXPECT_EFFECTIVE_BATCH", a.expect_effective_batch))
    if a.model_type not in ("baseline", "titans"):
        raise ValueError(f"model_type must be baseline|titans, got {a.model_type!r}")
    if a.target_format not in ("answer_tags", "raw"):
        raise ValueError(f"target_format must be answer_tags|raw, got {a.target_format!r}")
    return a


def load_train_df(dataset_path: str, train_csv: str) -> pd.DataFrame:
    csv_path = os.path.join(dataset_path, train_csv)
    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path).dropna(subset=["input_ir", "label_ir"])
    print(f"  {len(df):,} training examples found")
    if len(df) != 79409:
        print(f"  WARNING: expected 79,409 rows (the canonical training corpus). "
              f"Got {len(df):,}. If this is the superseded v0 corpus (98,216 rows) "
              f"the run will NOT be comparable to the canonical results.")
    return df


def tokenize_batch(
    examples: Dict[str, List],
    tokenizer,
    max_length: int,
    target_format: str,
) -> Dict[str, List]:
    all_input_ids: List[List[int]] = []
    all_labels:    List[List[int]] = []

    for input_ir, label_ir in zip(examples["input_ir"], examples["label_ir"]):
        prompt = PROMPT_TEMPLATE.format(input_ir=input_ir.strip())
        body   = label_ir.strip()
        if target_format == "answer_tags":
            target = f"<answer>{body}</answer>" + tokenizer.eos_token
        else:
            target = body + tokenizer.eos_token

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]

        input_ids = (prompt_ids + target_ids)[:max_length]
        labels    = ([-100] * len(prompt_ids) + target_ids)[:max_length]

        if all(l == -100 for l in labels):
            continue

        all_input_ids.append(input_ids)
        all_labels.append(labels)

    return {"input_ids": all_input_ids, "labels": all_labels}


@dataclass
class CausalLMCollator:
    pad_token_id: int
    pad_to_multiple_of: int = 8

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        max_len = (
            (max_len + self.pad_to_multiple_of - 1)
            // self.pad_to_multiple_of
            * self.pad_to_multiple_of
        )
        input_ids, labels, attention_mask = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"]  + [self.pad_token_id] * pad)
            labels.append(   f["labels"]     + [-100]              * pad)
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad)

        return {
            "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
            "labels":         torch.tensor(labels,         dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def assert_fp32_master_weights(model, training_args) -> None:
    bad = [(n, p.dtype) for n, p in model.named_parameters()
           if p.requires_grad and p.dtype != torch.float32]
    if bad:
        raise RuntimeError(
            f"{len(bad)} trainable params are not fp32 (e.g. {bad[:3]}). "
            "This is the bf16 update-underflow bug: Adam steps at lr 2e-5 round "
            "to nothing for |w| >= 0.0078. Load with torch_dtype=torch.float32."
        )
    if getattr(training_args, "deepspeed", None) or getattr(training_args, "deepspeed_plugin", None):
        print("[guard] DeepSpeed active -- it maintains its own fp32 master copy.")
    n = sum(p.numel() for p in model.parameters())
    print(f"[guard] OK: all {n:,} params fp32; bf16 autocast={training_args.bf16}")

    w = torch.tensor(-2.0, dtype=torch.float32)
    assert (w + 2e-5).item() != -2.0, "fp32 cannot represent the update -- impossible"
    b = torch.tensor(-2.0, dtype=torch.bfloat16)
    assert (b + torch.tensor(2e-5, dtype=torch.bfloat16)).item() == -2.0
    print("[guard] fp32 step at lr 2e-5 lands; the same step in bf16 would vanish.")


def assert_effective_batch(training_args, args, n_examples: int) -> None:
    ws = training_args.world_size
    bs = training_args.per_device_train_batch_size
    ga = training_args.gradient_accumulation_steps
    eff = ws * bs * ga
    steps = -(-n_examples // eff)
    print(f"[guard] world_size={ws} x bs={bs} x accum={ga} = effective batch {eff}")
    print(f"[guard] {n_examples:,} examples -> {steps:,} optimizer steps "
          f"at lr {training_args.learning_rate}")
    if eff != args.expect_effective_batch:
        raise RuntimeError(
            f"Effective batch is {eff}, expected {args.expect_effective_batch}. "
            f"Launcher gave world_size={ws}; either fix --nproc_per_node or set "
            f"EXPECT_EFFECTIVE_BATCH={eff} deliberately. Both arms MUST match."
        )
    if eff != 2:
        print(f"[guard] NOTE: canonical recipe was effective batch 2 at lr 2e-5 "
              f"over 39,705 steps. This run deviates -- the retrained baseline is "
              f"an approximate, not exact, check against the 78.6% reference.")


_MEM_MARKERS = (".self_attn.memory.", ".self_attn.q_norm.",
                ".self_attn.k_norm.", ".self_attn.gate_proj.")


def _is_injected(name: str) -> bool:
    return any(m in name for m in _MEM_MARKERS)


class TitansTrainer(Trainer):
    def __init__(self, *args, memory_lr_mult: float = 1.0, **kwargs):
        self.memory_lr_mult = memory_lr_mult
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        from transformers.trainer_pt_utils import get_parameter_names
        from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS

        decay = set(n for n in get_parameter_names(self.model, ALL_LAYERNORM_LAYERS)
                    if "bias" not in n)
        base_lr = self.args.learning_rate
        mem_lr = base_lr * self.memory_lr_mult
        wd = self.args.weight_decay

        groups, counts = [], {}
        for inj, lr, tag in ((False, base_lr, "base"), (True, mem_lr, "injected")):
            for dec, w in ((True, wd), (False, 0.0)):
                ps = [p for n, p in self.model.named_parameters()
                      if p.requires_grad and _is_injected(n) == inj and (n in decay) == dec]
                if ps:
                    groups.append({"params": ps, "weight_decay": w, "lr": lr})
                    counts[f"{tag}/{'decay' if dec else 'nodecay'}"] = sum(x.numel() for x in ps)

        self.optimizer = torch.optim.AdamW(
            groups, lr=base_lr,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
            fused=True,
        )
        print(f"[guard] optimizer groups (memory_lr_mult={self.memory_lr_mult}):")
        for k, v in counts.items():
            print(f"[guard]   {k:<18} {v:>14,} params  lr="
                  f"{mem_lr if k.startswith('injected') else base_lr:.2e}")
        return self.optimizer


def main() -> None:
    args = config_from_env()

    use_cuda = torch.cuda.is_available()
    print(f"CUDA available: {use_cuda}")
    print(f"Model type:     {args.model_type}")
    print(f"Target format:  {args.target_format}")
    print(f"Output dir:     {args.output_dir}")
    if args.max_steps:
        print(f"SMOKE TEST: capping at {args.max_steps} optimizer steps")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading model: {args.model_name}")
    model = Qwen2ForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float32,
    )

    if args.model_type == "titans":
        model = inject_titans_memory(
            model,
            memory_type=args.memory_type,
            chunk_size=args.chunk_size,
            n_mem_hidden_mult=args.n_mem_hidden_mult,
            memory_bptt_window=args.memory_bptt_window,
            gate_init_bias=args.gate_init_bias,
        )
        print(f"  MAG gate cold-start: bias={args.gate_init_bias} -> "
              f"gate={torch.sigmoid(torch.tensor(args.gate_init_bias)):.4f} "
              f"(canonical run was 0.5000)")
    else:
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    df = load_train_df(args.dataset_path, args.train_csv)
    hf_dataset = Dataset.from_pandas(df[["input_ir", "label_ir"]])
    hf_dataset = hf_dataset.map(
        tokenize_batch,
        fn_kwargs={
            "tokenizer": tokenizer,
            "max_length": args.max_seq_length,
            "target_format": args.target_format,
        },
        batched=True,
        remove_columns=["input_ir", "label_ir"],
        desc="Tokenising",
    )
    print(f"  {len(hf_dataset):,} examples after tokenisation")

    if len(hf_dataset) == 0:
        raise RuntimeError(
            "No training examples survived tokenisation. "
            f"max_seq_length={args.max_seq_length} may be too short."
        )

    save_steps = min(5000, args.max_steps) if args.max_steps else 5000

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps if args.max_steps else -1,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        weight_decay=0.01,
        optim="adamw_torch_fused",
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        bf16=use_cuda,
        use_cpu=not use_cuda,
        logging_steps=10,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        seed=args.seed,
        dataloader_num_workers=4,
        report_to="tensorboard",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=(args.model_type == "titans"),
    )

    assert_fp32_master_weights(model, training_args)
    assert_effective_batch(training_args, args, len(hf_dataset))

    collator = CausalLMCollator(pad_token_id=tokenizer.pad_token_id)

    trainer = TitansTrainer(
        model=model,
        args=training_args,
        train_dataset=hf_dataset,
        data_collator=collator,
        memory_lr_mult=(args.memory_lr_mult if args.model_type == "titans" else 1.0),
    )

    last_checkpoint = None
    if os.path.isdir(args.output_dir):
        last_checkpoint = get_last_checkpoint(args.output_dir)
        if last_checkpoint is not None:
            print(f"Resuming from checkpoint: {last_checkpoint}")

    print("Starting training ...")
    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")

    if args.model_type == "titans":
        print("\nNow verify the memory module actually trained:")
        print(f"    CHECKPOINT={args.output_dir} python check_memory_trained.py")


if __name__ == "__main__":
    main()
