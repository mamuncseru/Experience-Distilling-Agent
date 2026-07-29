"""Retrieval over the skill library.

Two implementations behind one interface. `EmbeddingRetriever` is the real one
and uses all-MiniLM-L6-v2 straight through `transformers` (mean-pooled,
L2-normalised) rather than via `sentence-transformers`, which is not installed
here and would be one more dependency for one matrix multiply.

`LexicalRetriever` is not just a fallback for machines without the model — it
is the **retrieval ablation**. If embedding retrieval does not beat IDF-weighted
token overlap, then the retriever is not doing the work and the result should
say so. Reporting a skill-library win without checking this leaves open that any
index over past solutions would have done as well.

Retrieval precision is tracked separately from task success on purpose: an agent
that fails with the right skill in context has a reasoning problem, and one that
fails without it has a retrieval problem. Those need different fixes and look
identical in the success rate.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol, Sequence

from .skill import Skill

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)      # camelCase
    return _TOKEN.findall(text.lower().replace("_", " "))


def skill_text(skill: Skill) -> str:
    """What a skill is indexed by: its name, signature and description."""
    return f"{skill.name} {' '.join(skill.params)} {skill.description}"


class Retriever(Protocol):
    name: str

    def rank(self, query: str, skills: Sequence[Skill]) -> list[tuple[Skill, float]]: ...


class LexicalRetriever:
    """IDF-weighted token overlap. The ablation floor."""

    name = "lexical"

    def rank(self, query: str, skills):
        if not skills:
            return []
        docs = [Counter(tokenize(skill_text(s))) for s in skills]
        n = len(docs)
        df = Counter()
        for d in docs:
            df.update(d.keys())
        idf = {t: math.log((n + 1) / (c + 0.5)) + 1.0 for t, c in df.items()}

        q = Counter(tokenize(query))
        scored = []
        for skill, doc in zip(skills, docs):
            norm = math.sqrt(sum((idf.get(t, 1.0) * c) ** 2 for t, c in doc.items())) or 1.0
            score = sum(idf.get(t, 1.0) ** 2 * c * doc.get(t, 0) for t, c in q.items())
            scored.append((skill, score / norm))
        return sorted(scored, key=lambda kv: -kv[1])


class EmbeddingRetriever:
    """Mean-pooled MiniLM embeddings, cosine similarity."""

    name = "embedding"

    def __init__(self, model_id: str = DEFAULT_EMBED_MODEL, device: str = "cpu") -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        self.device = device
        self._cache: dict[str, object] = {}

    def _embed(self, texts: Sequence[str]):
        torch = self._torch
        missing = [t for t in texts if t not in self._cache]
        if missing:
            enc = self.tokenizer(list(missing), padding=True, truncation=True,
                                 max_length=256, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            for text, vec in zip(missing, pooled):
                self._cache[text] = vec
        return torch.stack([self._cache[t] for t in texts])

    def rank(self, query: str, skills):
        if not skills:
            return []
        mat = self._embed([skill_text(s) for s in skills])
        vec = self._embed([query])[0]
        scores = (mat @ vec).tolist()
        return sorted(zip(skills, scores), key=lambda kv: -kv[1])


def build_retriever(kind: str = "embedding", **kwargs) -> Retriever:
    """Build a retriever, degrading to lexical if the embedding model is absent."""
    if kind == "lexical":
        return LexicalRetriever()
    try:
        return EmbeddingRetriever(**kwargs)
    except Exception as exc:                       # no model cached, no torch
        print(f"[retrieve] embedding retriever unavailable ({exc}); using lexical")
        return LexicalRetriever()


def top_k(retriever: Retriever, query: str, skills: Sequence[Skill], k: int,
          min_score: float = 0.0) -> list[Skill]:
    ranked = retriever.rank(query, skills)
    return [s for s, score in ranked[:k] if score > min_score]
