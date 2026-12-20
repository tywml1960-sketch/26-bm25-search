"""BM25 ranking, written out.

TF-IDF (see mini-rag) rewards rare words but ignores document length in a
principled way. BM25 adds length normalization and term-frequency saturation,
which is why every search engine still uses it.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
LETTER_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
STOPWORDS = {"من", "في", "على", "عن", "مع", "هذا", "التي", "الذي", "the", "a", "an", "of", "to", "and"}


def tokenize(text: str) -> list[str]:
    text = DIACRITICS.sub("", text).translate(LETTER_MAP).lower()
    return [word for word in re.findall(r"\w+", text) if word not in STOPWORDS and len(word) > 1]


class BM25Index:
    """Okapi BM25 with k1 and b exposed, because those two numbers decide ranking."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 لازم يكون أكبر من صفر")
        if not 0 <= b <= 1:
            raise ValueError("b لازم يكون بين 0 و 1")
        self.k1 = k1
        self.b = b
        self.documents: list[str] = []
        self.tokens: list[list[str]] = []
        self.frequencies: list[Counter] = []
        self.doc_freq: Counter = Counter()
        self.average_length: float = 0.0

    def add(self, text: str) -> int:
        tokens = tokenize(text)
        self.documents.append(text)
        self.tokens.append(tokens)
        self.frequencies.append(Counter(tokens))
        for term in set(tokens):
            self.doc_freq[term] += 1
        total = sum(len(doc) for doc in self.tokens)
        self.average_length = total / len(self.tokens) if self.tokens else 0.0
        return len(self.documents) - 1

    def idf(self, term: str) -> float:
        """BM25's IDF with the +0.5 smoothing; negative values are floored at 0."""
        n = len(self.documents)
        df = self.doc_freq.get(term, 0)
        return max(0.0, math.log((n - df + 0.5) / (df + 0.5) + 1))

    def search(self, query: str, limit: int = 5) -> list[tuple[int, float, str]]:
        """Return (doc_id, score, text) sorted by score, ties broken by doc id."""
        terms = tokenize(query)
        if not terms or not self.documents:
            return []
        scored: list[tuple[int, float, str]] = []
        for doc_id, frequency in enumerate(self.frequencies):
            length = len(self.tokens[doc_id]) or 1
            score = 0.0
            for term in terms:
                count = frequency.get(term, 0)
                if not count:
                    continue
                denominator = count + self.k1 * (1 - self.b + self.b * length / (self.average_length or 1))
                score += self.idf(term) * count * (self.k1 + 1) / denominator
            if score > 0:
                scored.append((doc_id, round(score, 6), self.documents[doc_id]))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "k1": self.k1, "b": self.b, "documents": self.documents,
        }, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        index = cls(k1=payload["k1"], b=payload["b"])
        for document in payload["documents"]:
            index.add(document)
        return index
