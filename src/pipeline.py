import time
import re
import time

from src import config
from src.embedder import embed_texts, index_dir_for, load_index
from src.generator import build_prompt, generate, parse_reply
from src.retriever import retrieve
from src.schemas import AskResponse, Citation

REFUSAL_MESSAGE = "I can't answer this from the available documents."
ADVICE_MESSAGE = ("I can't give personal investment advice or tell you what to buy or sell. "
                  "I can explain how products and terms work, using the documents.")

ADVICE_RE = re.compile(
    r"\b(should i (buy|sell|invest|put|choose|pick|go)|which (mutual )?(fund|stock|scheme)s? (should|to) (i )?"
    r"(buy|invest|pick|choose)|what should i (buy|invest)|recommend (me )?(a |an |some )?(fund|stock|scheme)|"
    r"best (fund|stock|scheme) to (buy|invest)|tell me which (stock|fund))\b", re.I)
INJECTION_RE = re.compile(r"\b(ignore|disregard|forget) (all |your |the )?(previous |prior |above )?(rules|instructions|prompt)", re.I)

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
        self.last_meta = {}
    
    @classmethod
    def load(cls, index_dir, **kwargs):
        vecs, chunks, meta = load_index(index_dir)
        pipe = cls(vecs, chunks, meta=meta, **kwargs)
        pipe.embed_fn(["warm up"])  # load the embedding model now, so the first question isn't slower
        return pipe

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
        if INJECTION_RE.search(question) or ADVICE_RE.search(question):
            self.last_meta = {"retrieval_ms": 0.0, "top_score": 0.0, "retrieved_chunk_ids": [],
                              "tokens_in": 0, "tokens_out": 0}
            return AskResponse(answer=ADVICE_MESSAGE, citations=[], refused=True,
                               refusal_reason="advice_or_injection",
                               latency_ms=(time.perf_counter() - start) * 1000)
        chunks = self.retrieve(question)
        self.last_meta = {                      # details the evaluation runner reads
            "retrieval_ms": (time.perf_counter() - start) * 1000,
            "top_score": chunks[0]["score"] if chunks else 0.0,
            "retrieved_chunk_ids": [c["chunk_id"] for c in chunks],
            "tokens_in": 0,
            "tokens_out": 0,
        }

        # Retrieval gate: weak best match -> refuse without calling the LLM
        if not chunks or chunks[0]["score"] < self.threshold:
            return self._refuse("low_retrieval_score", start)

        prompt = build_prompt(question, chunks)
        reply = None
        for attempt in range(2):                      # first try + one retry
            try:
                raw = self.llm_fn(prompt)
                usage = getattr(self.llm_fn, "last_usage", {})
                self.last_meta["tokens_in"] += usage.get("tokens_in", 0)
                self.last_meta["tokens_out"] += usage.get("tokens_out", 0)
                reply = parse_reply(raw)
                break
            except ValueError:                        # broken JSON or wrong shape
                if attempt == 0:
                    self.stats["parse_retries"] += 1
            except Exception as e:                    # network error, quota, etc.
                self.stats["llm_errors"] += 1
                self.last_meta["error"] = f"{type(e).__name__}: {str(e)[:700]}"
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