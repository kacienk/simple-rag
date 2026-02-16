from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from ..types import CorpusEntry


DEFAULT_CONFIG = {
    "settings": {
        "analysis": {
            "filter": {"pl_morfologik": {"type": "morfologik_stem"}},
            "analyzer": {
                "pl_lemma": {
                    "tokenizer": "standard",
                    "filter": ["lowercase", "pl_morfologik", "lowercase"],
                }
            },
        }
    },
    "mappings": {
        "properties": {
            "id": {"type": "keyword"},
            "domain": {"type": "keyword"},
            "date": {"type": "date"},
            "sentyment": {"type": "keyword"},
            "styl": {"type": "keyword"},
            "author": {"type": "keyword"},
            "text": {"type": "text", "analyzer": "pl_lemma"},
            "len_chars": {"type": "integer"},
            "vector": {
                "type": "dense_vector",
                "dims": 384,
                "index": True,
                "similarity": "cosine",
            },
        }
    },
}


class ElasticRetriever:
    def __init__(
        self,
        index_name: str,
        host: str = "http://localhost:9200",
        model: SentenceTransformer | None = None,
    ):
        self.es = Elasticsearch(host)
        self.index_name = index_name
        if model is None:
            self.model = SentenceTransformer("intfloat/multilingual-e5-small")
        else:
            self.model = model

    def create_index(self, config: dict | None = None, force: bool = False):
        if config is None:
            config = DEFAULT_CONFIG
        if self.es.indices.exists(index=self.index_name):
            if not force:
                raise ValueError(f"Index {self.index_name} already exists.")
            self.es.indices.delete(index=self.index_name)
        return self.es.indices.create(index=self.index_name, body=config)

    def bulk_add_data(
        self,
        points: list[CorpusEntry],
        batch_size: int = 256,
    ):
        actions = []
        for i, doc in tqdm(
            enumerate(points), total=len(points), desc="Adding points to ES"
        ):
            text = doc.get("text")
            text_with_prefix = (
                f"passage: {text}" if not text.startswith("passage:") else text
            )
            embedding = self.model.encode(text_with_prefix).tolist()
            len_chars = len(doc.get("text"))

            payload = {
                "text": text,
                "domain": doc.get("domain"),
                "date": doc.get("timestamp"),
                "sentyment": doc.get("sentyment"),
                "styl": doc.get("styl"),
                "url": doc.get("url"),
                "author": doc.get("author", "unknown"),
                "len_chars": len_chars,
                "vector": embedding,
            }

            action = {
                "_index": self.index_name,
                "_id": i,
                "_source": payload,
            }
            actions.append(action)

            if len(actions) >= batch_size or i == len(points) - 1:
                helpers.bulk(self.es, actions)
                actions = []

    def embed_query(self, query: str):
        query_with_prefix = (
            f"query: {query}" if not query.startswith("passage:") else query
        )
        return self.model.encode(query_with_prefix).tolist()

    def search_vector(
        self,
        query: str,
        top_k: int = 5,
        num_candidates: int = 200,
        query_filter: list[dict] | None = None,
    ) -> list[dict]:
        vector = self.embed_query(query)

        knn_query = {
            "field": "vector",
            "query_vector": vector,
            "k": top_k,
            "num_candidates": num_candidates,
        }

        if query_filter is not None:
            knn_query["filter"] = query_filter

        resp = self.es.search(index=self.index_name, knn=knn_query, _source=True)
        return resp["hits"]["hits"]

    def search_text(
        self, query: str, top_k: int = 5, query_filter: list[dict] | None = None
    ) -> list[dict]:
        es_query = {"match": {"text": {"query": query, "operator": "or"}}}

        if query_filter is not None:
            es_query = {"bool": {"must": es_query, "filter": query_filter}}

        resp = self.es.search(index=self.index_name, query=es_query, size=top_k)
        return resp["hits"]["hits"]

    def documents_count(self) -> int:
        return self.es.count(index=self.index_name)["count"]

    def get_document(self, doc_id: str) -> dict | None:
        try:
            resp = self.es.get(index=self.index_name, id=doc_id)
            return resp["_source"]
        except Exception:
            return None

    def get_document_text(self, doc_id: str) -> str | None:
        doc = self.get_document(doc_id)
        if doc is not None:
            return doc.get("text")
        return None

    def custom_search(self, es_query: dict, top_k: int = 5) -> list[dict]:
        resp = self.es.search(index=self.index_name, query=es_query, size=top_k)
        return resp["hits"]["hits"]

    def add_point(self, doc_id: str, payload: dict):
        self.es.index(index=self.index_name, id=doc_id, body=payload)
