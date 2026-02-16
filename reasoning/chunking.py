from transformers import AutoTokenizer


class Chunker:
    def __init__(self, model_name="unsloth/Meta-Llama-3.1-8B-Instruct"):
        self.tokenizer = None
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def chunk(self, text: str, window_size: int = 200) -> list[str]:
        if not text:
            return []

        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        chunks = []
        total_tokens = len(tokens)

        step = max(1, window_size)
        for i in range(0, total_tokens, step):
            chunk_ids = tokens[i : i + window_size]
            chunk_text = self.tokenizer.decode(chunk_ids, skip_special_tokens=True)
            chunks.append(chunk_text)

        return chunks
