"""Minimal, runnable RAG retrieval demo.

Public demo only: indexes the small set of *sample* policy documents in
``sample_docs/`` (written for this demo, not real clinical policy) and answers
questions with cited, extractive answers. No API keys, no downloads.

The retrieval layer mirrors the production design (chunk -> embed -> vector
search -> grounded answer with citations) using TF-IDF vectors so it runs
anywhere. Swap ``TfidfVectorizer`` for a sentence-embedding model and the
NumPy search for FAISS/Pinecone to scale it up.

Usage:
    python rag_demo.py "How long do I have to complete hand hygiene training?"
    python rag_demo.py --eval
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

DOCS_DIR = Path(__file__).parent / "sample_docs"


@dataclass
class Chunk:
    doc: str
    text: str


def chunk_documents(docs_dir: Path = DOCS_DIR, max_words: int = 60) -> list[Chunk]:
    """Split each markdown document into paragraph chunks of at most ``max_words``."""
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        for para in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
            if para.lstrip().startswith("#"):  # skip document titles
                continue
            para = " ".join(para.split())
            if not para:
                continue
            words = para.split()
            for i in range(0, len(words), max_words):
                chunks.append(Chunk(path.stem, " ".join(words[i : i + max_words])))
    return chunks


def _stem(token: str) -> str:
    """Tiny suffix stemmer so 'approve', 'approved' and 'approval' match."""
    for suffix in ("ation", "ing", "al", "ed", "es", "e", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def _tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in ENGLISH_STOP_WORDS]


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            tokenizer=_tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()  # cosine: rows are L2-normalised
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]


def answer(retriever: Retriever, question: str, k: int = 3, min_score: float = 0.05) -> str:
    """Grounded extractive answer: best-matching sentences, each with its source.

    Refuses rather than guesses when retrieval confidence is low, the same
    guardrail used to cut hallucinations in the production assistant.
    """
    hits = [h for h in retriever.search(question, k) if h[1] >= min_score]
    if not hits:
        return "I couldn't find this in the indexed policies. Please contact the policy owner."
    q_terms = set(retriever.vectorizer.build_analyzer()(question))
    best: list[tuple[float, str, str]] = []
    for chunk, score in hits:
        for sent in re.split(r"(?<=[.!?])\s+", chunk.text):
            overlap = len(q_terms & set(retriever.vectorizer.build_analyzer()(sent)))
            if overlap:
                best.append((overlap + score, sent, chunk.doc))
    best.sort(reverse=True)
    lines = [f"- {s} [source: {d}]" for _, s, d in best[:2]] or [f"- {hits[0][0].text} [source: {hits[0][0].doc}]"]
    return "\n".join(lines)


# Small labelled set for retrieval evaluation (question -> document that answers it).
EVAL_SET = [
    ("When must new staff finish hand hygiene training?", "hand_hygiene"),
    ("How long should I scrub hands with soap?", "hand_hygiene"),
    ("Who can approve access to patient records?", "records_access"),
    ("How quickly must a privacy breach be reported?", "records_access"),
    ("What is the maximum overtime shift length?", "staffing"),
    ("How much notice is needed to swap a shift?", "staffing"),
    ("When should a fall risk assessment be done?", "fall_prevention"),
    ("Which patients need bed alarms?", "fall_prevention"),
]


def evaluate(retriever: Retriever, k: int = 3) -> dict[str, float]:
    hits_at_1 = hits_at_k = 0
    rr = 0.0
    for question, doc in EVAL_SET:
        ranked = [c.doc for c, _ in retriever.search(question, k)]
        hits_at_1 += ranked[:1] == [doc]
        hits_at_k += doc in ranked
        rr += 1 / (ranked.index(doc) + 1) if doc in ranked else 0
    n = len(EVAL_SET)
    return {"hit@1": hits_at_1 / n, f"hit@{k}": hits_at_k / n, "mrr": rr / n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="question to ask the policy assistant")
    parser.add_argument("--eval", action="store_true", help="run the retrieval evaluation")
    args = parser.parse_args()

    retriever = Retriever(chunk_documents())
    if args.eval:
        for name, value in evaluate(retriever).items():
            print(f"{name:>6}: {value:.2f}")
    else:
        print(answer(retriever, args.question or "How long should I scrub hands with soap?"))


if __name__ == "__main__":
    main()
