"""Local transformers backend. Qwen2.5-Coder-7B-Instruct on the A40s.

torch and transformers are imported lazily so the whole project stays runnable
on a login node with no GPU, which is where the tests run.
"""

from __future__ import annotations

from typing import Sequence

from .base import Completion, Message

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"


class HFBackend:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        max_input_tokens: int = 8192,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_id
        self.max_input_tokens = max_input_tokens
        self._torch = torch

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=getattr(torch, dtype),
            device_map=device_map,
        )
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(
        self,
        messages: Sequence[Message],
        max_new_tokens: int = 900,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> Completion:
        torch = self._torch
        if seed is not None:
            torch.manual_seed(seed)

        text = self.tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
        enc = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=self.max_input_tokens
        ).to(self.model.device)

        kwargs = dict(max_new_tokens=max_new_tokens,
                      pad_token_id=self.tokenizer.pad_token_id)
        if temperature and temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kwargs.update(do_sample=False)

        with torch.no_grad():
            out = self.model.generate(**enc, **kwargs)

        prompt_len = int(enc["input_ids"].shape[1])
        completion_ids = out[0][prompt_len:]
        completion = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        return Completion(completion, prompt_len, int(completion_ids.shape[0]))
