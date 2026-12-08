"""LoRA SFT for the extractor. Runs on a single GPU (free Colab/Kaggle T4 is enough
for a 1.5B model). Heavy imports are inside the function so the rest of the repo -
and its tests - import fine on a machine with no GPU and no ML stack.

Why LoRA: we only need to teach the model a format and a normalisation habit, not
new world knowledge. LoRA adapts <1% of parameters, fits in T4 memory, and trains
in well under an hour on 500 examples.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .data import load_jsonl


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    data_dir: str = "data"
    output_dir: str = "artifacts/adapter"
    epochs: float = 2.0
    lr: float = 2e-4
    batch_size: int = 4
    grad_accum: int = 4
    max_seq_len: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 0
    target_modules: tuple[str, ...] = field(
        default_factory=lambda: ("q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"))


def _to_text(tokenizer, rec: dict) -> dict:
    """Render one record as a full chat string ending in the gold JSON."""
    msgs = rec["messages"] + [{"role": "assistant", "content": rec["completion"]}]
    return {"text": tokenizer.apply_chat_template(msgs, tokenize=False)}


def train(cfg: TrainConfig) -> str:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = load_jsonl(Path(cfg.data_dir) / "train.jsonl")
    ds = Dataset.from_list([_to_text(tok, r) for r in rows])

    # bf16 only on Ampere+ (compute capability >= 8.0); a T4 is 7.5 and needs fp16,
    # or the LoRA gemm raises "only supported for ... capability 8.0 or higher".
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
    )
    peft_cfg = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules), task_type="CAUSAL_LM",
    )
    sft_cfg = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        max_length=cfg.max_seq_len,
        logging_steps=10,
        save_strategy="epoch",
        bf16=use_bf16,
        fp16=not use_bf16,
        seed=cfg.seed,
        report_to="none",
        packing=False,
    )
    trainer = SFTTrainer(model=model, args=sft_cfg, train_dataset=ds,
                         peft_config=peft_cfg, processing_class=tok)
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tok.save_pretrained(cfg.output_dir)
    return cfg.output_dir
