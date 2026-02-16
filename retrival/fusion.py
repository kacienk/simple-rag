from sentence_transformers import SentenceTransformer

from ..types import RetrievalResult
from .elastic import ElasticRetriever
from .qdrant import QdrantRetriever


class FusionRetriever:
    def __init__(
        self,
        elastic_index_name: str,
        qdrant_collection_name: str,
        elastic_host: str = "localhost",
        elastic_port: int = 9200,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        model: SentenceTransformer | None = None,
    ):
        self.elastic_retriever = ElasticRetriever(
            index_name=elastic_index_name,
            host=f"http://{elastic_host}:{elastic_port}",
            model=model,
        )
        self.qdrant_retriever = QdrantRetriever(
            collection_name=qdrant_collection_name,
            host=qdrant_host,
            port=qdrant_port,
            model=model,
        )

    def retrieve(
        self,
        elastic_query: str,
        qdrant_query: str | None = None,
        top_k: int = 5,
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> list[dict]:
        if qdrant_query is None:
            qdrant_query = elastic_query
        elastic_results = self.elastic_retriever.search_text(elastic_query, top_k=top_k)
        qdrant_results = self.qdrant_retriever.search(qdrant_query, top_k=top_k)

        results: dict[int, RetrievalResult] = {}

        for i, res in enumerate(elastic_results):
            doc_id = int(res["_id"])
            results[doc_id] = {
                "id": doc_id,
                "score": 0.0,
                "elastic_rank": i + 1,
                "qdrant_rank": float("inf"),
            }

        for i, res in enumerate(qdrant_results.points):
            doc_id = res.id
            if doc_id in results:
                results[doc_id]["qdrant_rank"] = i + 1
            else:
                results[doc_id] = {
                    "id": doc_id,
                    "score": 0.0,
                    "elastic_rank": float("inf"),
                    "qdrant_rank": i + 1,
                }

        combined_results: list[RetrievalResult] = []
        for res in results.values():
            res["score"] = self.fusion_score(
                elastic_rank=res["elastic_rank"],
                qdrant_rank=res["qdrant_rank"],
                alpha=alpha,
                beta=beta,
            )
            combined_results.append(res)

        combined_results.sort(key=lambda x: x["score"], reverse=True)
        return combined_results[:top_k]

    def fusion_score(
        self,
        elastic_rank: float,
        qdrant_rank: float,
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> float:
        return (alpha / elastic_rank) + (beta / qdrant_rank)
