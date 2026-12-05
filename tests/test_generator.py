import numpy as np

from src.generator import build_prompt, parse_reply
from src.pipeline import RagPipeline, REFUSAL_MESSAGE

CHUNKS = [{"chunk_id": 10 + i, "doc": f"doc{i}", "page": i + 1, "text": f"text number {i}"}
          for i in range(3)]
VECS = np.eye(3, dtype=np.float32)


def fake_embed(texts):  # every query points at chunk 0
    return np.array([[1.0, 0.0, 0.0]] * len(texts), dtype=np.float32)


def make(llm_fn, threshold=0.0, embed_fn=fake_embed):
    return RagPipeline(VECS, CHUNKS, k=3, threshold=threshold, llm_fn=llm_fn, embed_fn=embed_fn)


GOOD = '{"can_answer": true, "answer": "It is X.", "used_passages": [1]}'


def test_prompt_contains_every_passage_with_its_number():
    retrieved = [dict(c, score=1.0) for c in CHUNKS]
    prompt = build_prompt("What is X?", retrieved)
    for i, c in enumerate(CHUNKS, start=1):
        assert f"[{i}]" in prompt and c["text"] in prompt


def test_code_fences_are_stripped():
    reply = parse_reply("```json\n" + GOOD + "\n```")
    assert reply.can_answer is True and reply.used_passages == [1]


def test_malformed_reply_gives_safe_refusal_not_exception():
    pipe = make(lambda prompt: "this is not json")
    r = pipe.answer("What is X?")
    assert r.refused and r.refusal_reason == "invalid_model_reply"
    assert r.answer == REFUSAL_MESSAGE and r.citations == []
    assert pipe.stats["parse_failures"] == 1


def test_citations_come_from_metadata_not_model_text():
    liar = ('{"can_answer": true, "answer": "x", "used_passages": [1], '
            '"doc": "FAKE", "page": 999}')
    r = make(lambda prompt: liar).answer("What is X?")
    assert not r.refused
    assert (r.citations[0].doc, r.citations[0].page, r.citations[0].chunk_id) == ("doc0", 1, 10)


def test_invalid_passage_numbers_are_ignored():
    reply = '{"can_answer": true, "answer": "x", "used_passages": [1, 99, -1, 1]}'
    r = make(lambda prompt: reply).answer("What is X?")
    assert len(r.citations) == 1


def test_retry_once_then_succeed():
    calls = []

    def flaky(prompt):
        calls.append(1)
        return "oops" if len(calls) == 1 else GOOD

    pipe = make(flaky)
    r = pipe.answer("What is X?")
    assert not r.refused and len(calls) == 2 and pipe.stats["parse_retries"] == 1


def test_can_answer_false_gives_refusal_without_citations():
    r = make(lambda p: '{"can_answer": false, "answer": "", "used_passages": []}').answer("Q?")
    assert r.refused and r.refusal_reason == "not_in_documents" and r.citations == []


def test_retrieval_gate_skips_the_llm():
    calls = []
    zero_embed = lambda texts: np.zeros((len(texts), 3), dtype=np.float32)  # every score is 0
    pipe = make(lambda p: calls.append(1) or GOOD, threshold=0.5, embed_fn=zero_embed)
    r = pipe.answer("What is the capital of France?")
    assert r.refused and r.refusal_reason == "low_retrieval_score" and calls == []