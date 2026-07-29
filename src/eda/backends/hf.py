"""Local transformers backend. Qwen2.5-Coder-7B-Instruct on the A40s.

torch and transformers are imported lazily so the whole project stays runnable
on a login node with no GPU, which is where the tests run.
"""

from __future__ import annotations

from typing import Sequence

from .base import Completion, Message

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"


def resolve_local(model_id: str) -> str:
    """Map a repo id to its cached snapshot directory, or pass a path through.

    transformers 4.57 probes the hub during tokenizer construction even when
    every file is already cached, and `HF_HUB_OFFLINE=1` turns that probe into
    a hard `OfflineModeIsEnabled` rather than a graceful fallback. Handing
    `from_pretrained` a real directory short-circuits the probe, so the compute
    node never needs the network.
    """
    import os

    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download

    return snapshot_download(model_id, local_files_only=True)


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

        path = resolve_local(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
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
