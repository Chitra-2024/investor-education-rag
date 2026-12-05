import time

from src import config
from src.embedder import embed_texts, index_dir_for, load_index
from src.generator import build_prompt, generate, parse_reply
from src.retriever import retrieve
from src.schemas import AskResponse, Citation

REFUSAL_MESSAGE = "I can't answer this from the available documents."


def build_citations(used_passages, chunks):
    """Turn passage numbers (1-based) into Citations using the chunks' own metadata.
    Numbers that don't point at a retrieved chunk are ignored, and nothing the model wrote is trusted."""
    citations, seen = [], set()
    for n in used_passages:
        if 1 <= n <= len(chunks) and n not in seen:
            seen.add(n)
            c = chunks[n - 1]
            citations.append(Citation(doc=c["doc"], page=c["page"], chunk_id=c["chunk_id"]))
    return citations


class RagPipeline:
    def __init__(self, vecs, chunks, meta=None, k=config.TOP_K,
                 threshold=config.SCORE_THRESHOLD, llm_fn=generate, embed_fn=embed_texts):
        self.vecs, self.chunks, self.meta = vecs, chunks, meta
        self.k, self.threshold = k, threshold
        self.llm_fn, self.embed_fn = llm_fn, embed_fn
        self.stats = {"parse_retries": 0, "parse_failures": 0, "llm_errors": 0}

    @classmethod
    def load(cls, index_dir, **kwargs):
        vecs, chunks, meta = load_index(index_dir)
        return cls(vecs, chunks, meta=meta, **kwargs)

    @property
    def n_chunks(self):
        return len(self.chunks)

    def retrieve(self, question):
        query_vec = self.embed_fn([question])[0]
        return retrieve(query_vec, self.vecs, self.chunks, k=self.k)

    def _refuse(self, reason, start):
        return AskResponse(answer=REFUSAL_MESSAGE, citations=[], refused=True,
                           refusal_reason=reason,
                           latency_ms=(time.perf_counter() - start) * 1000)

    def answer(self, question):
        start = time.perf_counter()
        chunks = self.retrieve(question)

        # Retrieval gate: weak best match -> refuse without calling the LLM
        if not chunks or chunks[0]["score"] < self.threshold:
            return self._refuse("low_retrieval_score", start)

        prompt = build_prompt(question, chunks)
        reply = None
        for attempt in range(2):                      # first try + one retry
            try:
                reply = parse_reply(self.llm_fn(prompt))
                break
            except ValueError:                        # broken JSON or wrong shape
                if attempt == 0:
                    self.stats["parse_retries"] += 1
            except Exception:                         # network error, quota, etc.
                self.stats["llm_errors"] += 1
                return self._refuse("llm_error", start)
        if reply is None:
            self.stats["parse_failures"] += 1
            return self._refuse("invalid_model_reply", start)

        if not reply.can_answer:
            return self._refuse("not_in_documents", start)

        citations = build_citations(reply.used_passages, chunks)
        if not reply.answer.strip() or not citations:  # an answer without a source is not allowed
            return self._refuse("no_citation", start)

        return AskResponse(answer=reply.answer.strip(), citations=citations, refused=False,
                           refusal_reason=None,
                           latency_ms=(time.perf_counter() - start) * 1000)


def load_pipeline(size=config.CHUNK_SIZE, mode="char", **kwargs):
    return RagPipeline.load(index_dir_for(size, mode), **kwargs)