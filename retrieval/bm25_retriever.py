"""BM25 sparse retriever implementation and tokenizer for scientific text."""
import math
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from configs.config import get_settings
from configs.logger import setup_logger
from retrieval.dense_retriever import RetrievedChunk
from retrieval.vector_store import QdrantVectorStore, VectorStoreInterface

logger = setup_logger("bm25_retriever")

# Common English stopwords suitable for scientific retrieval
DEFAULT_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's", "me",
    "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on", "once",
    "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd",
    "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", "where",
    "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't",
    "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}


def tokenize_scientific_text(text: str, remove_stopwords: bool = True) -> List[str]:
    """
    Tokenizes text while preserving scientific and technical terminology:
    - Preserves hyphenated terms, alphanumeric identifiers, and model tags (e.g. 'bge-base-en-v1.5', 'r^2', 'qwen2.5', 'c2-routing').
    - Converts tokens to lowercase.
    - Strips isolated punctuation.
    - Optionally filters standard non-content stopwords while preserving short domain acronyms.
    """
    if not text:
        return []

    # Match sequences containing alphanumeric characters, dots, hyphens, carets, or underscores
    # that begin and end with an alphanumeric character
    raw_tokens = re.findall(r"[a-zA-Z0-9]+(?:[-_./^][a-zA-Z0-9]+)*", text.lower())

    tokens = []
    for tok in raw_tokens:
        clean_tok = tok.strip("._-")
        if not clean_tok:
            continue
        if remove_stopwords and clean_tok in DEFAULT_STOPWORDS:
            continue
        tokens.append(clean_tok)

    return tokens


class BM25RetrievedChunk(RetrievedChunk):
    """Retrieved chunk from BM25 sparse search with explicit bm25_score."""
    bm25_score: float = 0.0


class BM25Retriever:
    """
    In-memory BM25Okapi sparse retriever over chunk collection.
    Builds the inverted index directly from Qdrant vector store chunks or parsed documents.
    """

    def __init__(
        self,
        vector_store: Optional[VectorStoreInterface] = None,
        k1: float = 1.5,
        b: float = 0.75,
        exclude_sections: Optional[List[str]] = None,
        build_on_init: bool = True
    ):
        settings = get_settings()
        self.k1 = k1
        self.b = b
        self.exclude_sections = (
            exclude_sections if exclude_sections is not None
            else getattr(settings.retrieval, "exclude_sections", ["References"])
        )
        self.vector_store = vector_store

        # Inverted index data structures
        self.corpus_chunks: List[Dict[str, Any]] = []
        self.chunk_id_to_idx: Dict[str, int] = {}
        self.doc_lens: List[int] = []
        self.avg_doc_len: float = 0.0
        self.doc_freqs: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.term_freqs: List[Dict[str, int]] = []
        self.num_docs: int = 0

        if build_on_init:
            self._build_index()

    @property
    def chunk_ids(self) -> List[str]:
        return [c["chunk_id"] for c in self.corpus_chunks]

    def build_from_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Builds BM25 index directly from a provided list of chunk dicts/payloads."""
        start_time = time.perf_counter()
        filtered_chunks = []
        excluded_count = 0
        for c in chunks:
            payload = c.get("payload") or {}
            sec = c.get("section") or payload.get("section", "")
            if self.exclude_sections and sec in self.exclude_sections:
                excluded_count += 1
                continue
            chunk_dict = dict(payload)
            if "chunk_id" in c:
                chunk_dict["chunk_id"] = c["chunk_id"]
            if "text" in c:
                chunk_dict["text"] = c["text"]
            if "section" in c:
                chunk_dict["section"] = c["section"]
            filtered_chunks.append(chunk_dict)

        self.corpus_chunks = filtered_chunks
        self.num_docs = len(filtered_chunks)
        self.chunk_id_to_idx = {c["chunk_id"]: i for i, c in enumerate(filtered_chunks)}

        self.doc_lens = []
        self.doc_freqs = {}
        self.term_freqs = []

        total_tokens = 0
        for doc in filtered_chunks:
            text = doc.get("text", "")
            tokens = tokenize_scientific_text(text)
            self.doc_lens.append(len(tokens))
            total_tokens += len(tokens)

            tf: Dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.term_freqs.append(tf)

            for t in tf.keys():
                self.doc_freqs[t] = self.doc_freqs.get(t, 0) + 1

        self.avg_doc_len = total_tokens / max(1, self.num_docs)

        # Precompute Robertson-Spärck Jones IDF with smoothing
        self.idf = {}
        for term, df in self.doc_freqs.items():
            self.idf[term] = math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)

        duration = time.perf_counter() - start_time
        logger.info(
            f"Built BM25 index over {self.num_docs} chunks ({excluded_count} excluded) in {duration:.3f}s"
        )

    def _build_index(self) -> None:
        """Fetches all chunks from the vector store, applies exclusion filters, and builds BM25 index."""
        start_time = time.perf_counter()
        logger.info("Building BM25 sparse index from vector store...")

        if self.vector_store is None:
            self.vector_store = QdrantVectorStore()

        client = getattr(self.vector_store, "client", None)
        col_name = getattr(self.vector_store, "collection_name", "scholar_papers")

        all_points = []
        offset = None
        while True:
            scroll_res = client.scroll(
                collection_name=col_name,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            points, next_offset = scroll_res
            all_points.extend(points)
            if next_offset is None or not points:
                break
            offset = next_offset

        raw_chunks = [p.payload or {} for p in all_points]
        self.build_from_chunks(raw_chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> List[RetrievedChunk]:
        """
        Executes BM25Okapi scoring for the query and returns top_k RetrievedChunks.
        """
        if not query.strip() or self.num_docs == 0:
            return []

        query_tokens = tokenize_scientific_text(query)
        if not query_tokens:
            return []

        # Calculate scores across matching documents
        scores = [0.0] * self.num_docs
        for q_token in query_tokens:
            if q_token not in self.doc_freqs:
                continue
            idf_val = self.idf[q_token]

            for doc_idx, tf_dict in enumerate(self.term_freqs):
                if q_token not in tf_dict:
                    continue
                tf = tf_dict[q_token]
                doc_len = self.doc_lens[doc_idx]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                scores[doc_idx] += idf_val * (numerator / denominator)

        # Get top_k document indices with non-zero scores (or top_k sorted)
        doc_score_pairs: List[Tuple[int, float]] = [
            (idx, score) for idx, score in enumerate(scores) if score > 0.0
        ]
        # Sort descending by score, deterministic tie-breaking on chunk_id ascending
        doc_score_pairs.sort(key=lambda x: (-x[1], str(self.corpus_chunks[x[0]]["chunk_id"])))

        results: List[RetrievedChunk] = []
        for doc_idx, score in doc_score_pairs[:top_k]:
            payload = self.corpus_chunks[doc_idx]
            chunk = BM25RetrievedChunk(
                chunk_id=payload.get("chunk_id", ""),
                arxiv_id=payload.get("arxiv_id", ""),
                title=payload.get("title", ""),
                authors=payload.get("authors", []),
                section=payload.get("section", "unknown"),
                page_start=payload.get("page_start", 1),
                page_end=payload.get("page_end", 1),
                chunk_index=payload.get("chunk_index", 0),
                text=payload.get("text", ""),
                similarity_score=round(float(score), 4),
                bm25_score=round(float(score), 4)
            )
            results.append(chunk)

        return results


_bm25_instance: Optional[BM25Retriever] = None


def get_bm25_retriever(
    reload: bool = False,
    vector_store: Optional[QdrantVectorStore] = None
) -> BM25Retriever:
    """Singleton getter for BM25Retriever."""
    global _bm25_instance
    if _bm25_instance is None or reload:
        _bm25_instance = BM25Retriever(vector_store=vector_store)
    return _bm25_instance
