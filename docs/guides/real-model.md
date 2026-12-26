# Running with a real model

The real policy backend (`src/eda/backends/hf.py`) loads a local Hugging Face
causal LM in `bfloat16` via `transformers` and pairs it with the
`all-MiniLM-L6-v2` embedding retriever (`src/eda/library/retrieve.py`).

---

## Requirements

- A CUDA GPU with enough VRAM for `Qwen/Qwen2.5-Coder-7B-Instruct` in
  `bfloat16` (~16 GB weights + KV cache; tested on a single 48 GB A40).
- Dependencies from `requirements.txt` (`torch`, `transformers`,
  `huggingface_hub`, `numpy`).
- Cached weights for `Qwen/Qwen2.5-Coder-7B-Instruct` and
  `sentence-transformers/all-MiniLM-L6-v2`.

If your machine has internet access, pre-populate the Hugging Face cache once:

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-Coder-7B-Instruct')
snapshot_download('sentence-transformers/all-MiniLM-L6-v2')
"
```

---

## Offline / air-gapped compute nodes

`HFBackend` resolves the model ID via `resolve_local()`
(`huggingface_hub.snapshot_download(model_id, local_files_only=True)` or a
local directory path) before calling `AutoTokenizer.from_pretrained` and
`AutoModelForCausalLM.from_pretrained`. This avoids hub probes that fail when
`HF_HUB_OFFLINE=1` is set on compute nodes without outbound internet.

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
```

---

## Common commands

Run the Phase 0f falsification probe on `dev`:

```bash
python -u -m eda.cli probe \
  --backend hf \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --split dev \
  --max-steps 10 \
  --out runs/probe-dev-qwen7b
```

Run a single Phase 5 experiment cell:

```bash
python -u -m eda.cli run \
  --arm skills \
  --seed 1 \
  --backend hf \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --max-steps 10 \
  --checkpoints 0,10,25,50 \
  --out runs/exp/skills-s1
```

### Useful flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` | `Qwen/Qwen2.5-Coder-7B-Instruct` | HF repo ID or local snapshot directory |
| `--max-steps` | `6` | Max write → run → observe attempts per task (use `10` for the calibrated 7B runs) |
| `--k` | `4` | Number of skills or trajectories retrieved per task |
| `--budget-tokens` | `1200` | Token budget for `recall` |
| `--retriever` | `embedding` | `embedding` (`all-MiniLM-L6-v2`) or `lexical` (IDF token overlap ablation) |
| `--checkpoints` | `0,10,20,30,40,50` | Comma-separated stream task counts at which to run the frozen probe |
| `--probe-split` | `probe` | Split evaluated at each checkpoint (`dev` for ceiling checks, `probe` for Phase 5) |
