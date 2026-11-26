import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_demo import Retriever, answer, chunk_documents, evaluate  # noqa: E402


def test_retrieval_quality():
    metrics = evaluate(Retriever(chunk_documents()))
    assert metrics["hit@3"] >= 0.85


def test_answer_cites_source():
    out = answer(Retriever(chunk_documents()), "How long should I scrub hands with soap?")
    assert "20 seconds" in out and "[source: hand_hygiene]" in out


def test_refuses_out_of_scope():
    out = answer(Retriever(chunk_documents()), "What is the cafeteria menu on Friday?")
    assert "couldn't find" in out
