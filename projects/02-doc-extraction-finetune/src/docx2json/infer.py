"""Run a Hugging Face model (base, or base + LoRA adapter) over a list of
invoice texts and return the raw string outputs. GPU-side; lazy imports.
"""
from __future__ import annotations

from .prompts import chat_messages


class HFExtractor:
    def __init__(self, base_model: str, adapter_dir: str | None = None,
                 max_new_tokens: int = 320):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(base_model)
        self.tok.padding_side = "left"   # correct batched generation for decoder-only models
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            device_map="auto",
        )
        if adapter_dir:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_dir)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def predict(self, texts: list[str], batch_size: int = 8) -> list[str]:
        import torch

        outputs: list[str] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            prompts = [self.tok.apply_chat_template(chat_messages(t), tokenize=False,
                                                    add_generation_prompt=True)
                       for t in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=1024).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                          do_sample=False, pad_token_id=self.tok.pad_token_id)
            for j in range(len(chunk)):
                new = gen[j][enc["input_ids"].shape[1]:]
                outputs.append(self.tok.decode(new, skip_special_tokens=True))
        return outputs
