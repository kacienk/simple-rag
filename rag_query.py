from .reasoning.chunking import Chunker
from .reasoning.prompt import PromptBuilder, PromptMode
from .retrival.fusion import FusionRetriever
import ollama


class RAGQuery:
    def __init__(
        self,
        retriever: FusionRetriever,
        top_k: int = 2,
        model_name: str = "llama3.1:8b",
    ):
        self.retriever = retriever
        self.prompt_builder = PromptBuilder()
        self.chunker = Chunker()
        self.top_k = top_k
        self.model_name = model_name

    def generate_prompt(
        self, user_query: str, mode: PromptMode, chunk_size: int = 200
    ) -> str:
        retrieved_docs = self.retriever.retrieve(user_query, top_k=self.top_k)
        context_chunks = []
        for doc in retrieved_docs:
            text = self.retriever.elastic_retriever.get_document_text(doc["id"])
            chunks = self.chunker.chunk(text, window_size=chunk_size)
            context_chunks.extend(chunks)

        context_text = "\n---\n"
        for i, chunk in enumerate(context_chunks):
            context_text += f"[{i + 1}]: {chunk}\n---\n"
        prompt = self.prompt_builder.build(
            user_query=user_query, context_text=context_text, mode=mode
        )
        return prompt

    def query(
        self, user_query: str, mode: PromptMode = "strict", chunk_size: int = 200
    ) -> str:
        prompt = self.generate_prompt(user_query, mode=mode, chunk_size=chunk_size)

        response = ollama.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2, "max_tokens": 1000},
        )

        return response["message"]["content"]
