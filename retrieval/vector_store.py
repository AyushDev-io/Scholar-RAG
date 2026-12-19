"""Qdrant persistent vector store implementation with decoupled interface."""
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from configs.config import get_settings
from configs.logger import setup_logger, OperationTimer

if TYPE_CHECKING:
    from ingestion.chunker import TextChunk

logger = setup_logger("vector_store")

_shared_local_clients: Dict[str, QdrantClient] = {}


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Converts a deterministic string chunk_id to a valid UUIDv5 string."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class VectorStoreInterface(ABC):
    """Abstract interface decoupling vector store operations from storage backend."""

    @abstractmethod
    def create_collection_if_not_exists(self, collection_name: str, vector_size: int) -> None:
        pass

    @abstractmethod
    def insert_chunks(self, chunks: List["TextChunk"], embeddings: List[List[float]]) -> int:
        pass

    @abstractmethod
    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        exclude_sections: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def get_collection_info(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def count(self) -> int:
        pass


class QdrantVectorStore(VectorStoreInterface):
    """
    Qdrant implementation supporting local persistent storage or remote server.
    """

    def __init__(
        self,
        storage_path: Optional[Path] = None,
        collection_name: Optional[str] = None,
        vector_size: int = 768,
        host: Optional[str] = None,
        port: Optional[int] = None
    ):
        settings = get_settings()
        self.collection_name = collection_name or settings.storage.collection_name
        self.vector_size = vector_size

        if host is not None and port is not None:
            # Remote / Docker server connection
            logger.info(f"Connecting to remote Qdrant at {host}:{port}")
            self.client = QdrantClient(host=host, port=port)
        else:
            # Local persistent disk storage
            path = storage_path or settings.storage.get_qdrant_path()
            path_str = str(Path(path).resolve())
            if path_str in _shared_local_clients:
                self.client = _shared_local_clients[path_str]
            else:
                logger.info(f"Initializing local persistent Qdrant at {path_str}")
                self.client = QdrantClient(path=path_str)
                _shared_local_clients[path_str] = self.client

        self.create_collection_if_not_exists(self.collection_name, self.vector_size)

    def create_collection_if_not_exists(self, collection_name: str, vector_size: int) -> None:
        """Creates collection with Cosine distance if it doesn't already exist."""
        collections_response = self.client.get_collections()
        existing_names = [col.name for col in collections_response.collections]

        if collection_name not in existing_names:
            logger.info(
                f"Creating Qdrant collection '{collection_name}' with vector size {vector_size} (Cosine)"
            )
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=qmodels.VectorParams(
                    size=vector_size,
                    distance=qmodels.Distance.COSINE
                )
            )
        else:
            logger.info(f"Collection '{collection_name}' already exists.")

    def insert_chunks(
        self,
        chunks: List["TextChunk"],
        embeddings: List[List[float]],
        batch_size: int = 64
    ) -> int:
        """
        Inserts chunks into Qdrant using deterministic UUIDs derived from chunk_id
        to ensure idempotent operations without duplicates.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Count mismatch: received {len(chunks)} chunks and {len(embeddings)} embeddings"
            )

        if not chunks:
            return 0

        total_inserted = 0
        points_to_insert = []

        for chunk, embedding in zip(chunks, embeddings):
            point_id = chunk_id_to_uuid(chunk.chunk_id)
            payload = chunk.to_dict()
            points_to_insert.append(
                qmodels.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
            )

        # Upsert in batches
        with OperationTimer(logger, "qdrant_batch_upsert"):
            for i in range(0, len(points_to_insert), batch_size):
                batch = points_to_insert[i:i + batch_size]
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch
                )
                total_inserted += len(batch)

        logger.info(
            f"Successfully upserted {total_inserted} chunk points into '{self.collection_name}'",
            extra={
                "operation": "vector_store_insert",
                "status": "success",
                "num_points": total_inserted
            }
        )
        return total_inserted

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        exclude_sections: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves top_k similar chunks by cosine similarity.
        Optionally filters out chunks whose section is in exclude_sections.
        Returns list of dicts with payload and score.
        """
        query_filter = None
        if exclude_sections:
            must_not_conditions = [
                qmodels.FieldCondition(
                    key="section",
                    match=qmodels.MatchValue(value=sec)
                )
                for sec in exclude_sections
            ]
            query_filter = qmodels.Filter(must_not=must_not_conditions)

        # In qdrant-client >= 1.7+, use query_points or search
        try:
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True
            ).points
        except (AttributeError, Exception):
            # Fallback for search method
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True
            )

        formatted_results = []
        for point in results:
            payload = point.payload or {}
            formatted_results.append({
                "score": float(point.score),
                "point_id": str(point.id),
                "payload": payload
            })

        return formatted_results

    def get_collection_info(self) -> Dict[str, Any]:
        """Inspects collection status and returns summary dict."""
        info = self.client.get_collection(collection_name=self.collection_name)
        return {
            "name": self.collection_name,
            "status": str(info.status),
            "points_count": getattr(info, "points_count", getattr(info, "vectors_count", 0)),
            "vector_size": self.vector_size
        }

    def count(self) -> int:
        """Returns the number of points in the collection."""
        res = self.client.count(collection_name=self.collection_name, exact=True)
        return res.count

