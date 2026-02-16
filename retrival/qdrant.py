from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct,
    VectorParams,
    Distance,
    Filter,
)
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from ..types import CorpusEntry


class QdrantRetriever:
    def __init__(
        self,
        collection_name: str,
        host: str = "localhost",
        port: int = 6333,
        model: SentenceTransformer | None = None,
    ):
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name
        if model is None:
            self.model = SentenceTransformer("intfloat/multilingual-e5-small")
        else:
            self.model = model

    def create_collection(self, vector_size: int = 384):
        return self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    def add_points(self, points: list[PointStruct]):
        self.client.upsert(collection_name=self.collection_name, points=points)

    def bulk_add_data(
        self,
        points: list[CorpusEntry],
        batch_size: int = 256,
    ):
        batch_points = []
        for i, doc in tqdm(
            enumerate(points), total=len(points), desc="Adding points to Qdrant"
        ):
            text = doc.get("text")
            text_with_prefix = (
                f"passage: {text}" if not text.startswith("passage:") else text
            )
            embedding = self.model.encode(text_with_prefix).tolist()
            len_chars = len(text)

            payload = {
                "domain": doc.get("domain"),
                "date": doc.get("timestamp"),
                "sentyment": doc.get("sentyment"),
                "styl": doc.get("styl"),
                "url": doc.get("url"),
                "author": doc.get("author", "unknown"),
                "len_chars": len_chars,
            }

            batch_points.append(PointStruct(id=i, vector=embedding, payload=payload))

            if len(batch_points) >= batch_size or i == len(points) - 1:
                self.add_points(batch_points)
                batch_points = []

    def search(self, query: str, top_k: int = 5, query_filter: Filter = None):
        vector = self.embed_query(query)

        return self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=top_k,
            query_filter=query_filter,
        )

    def embed_query(self, query: str):
        query_with_prefix = (
            f"query: {query}" if not query.startswith("query:") else query
        )
        return self.model.encode(query_with_prefix).tolist()

    def points_count(self) -> int:
        stats = self.client.get_collection(self.collection_name)
        return stats.points_count
