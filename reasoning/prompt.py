from typing import Literal


PromptMode = Literal["strict", "lenient"]


class PromptBuilder:
    STRICT_PROMPT_TEMPLATE = """Jesteś precyzyjnym asystentem AI. Twoim zadaniem jest odpowiedzieć na pytanie UŻYTKOWNIKA wyłącznie na podstawie sekcji ŹRÓDŁA.
ZASADY:
1. Jeśli odpowiedzi nie ma w źródłach, napisz: "BRAK INFORMACJI". Nie wymyślaj.
2. Każde twierdzenie musi być poparte cytatem w formacie.
3. Odpowiedź ma być zwięzła i po polsku.

ŹRÓDŁA:
{context_text}

PYTANIE UŻYTKOWNIKA:
{user_query}
"""

    LENIENT_PROMPT_TEMPLATE = """Odpowiedz na poniższe pytanie UŻYTKOWNIKA, korzystając z dostarczonych ŹRÓDEŁ.
    
ŹRÓDŁA:
{context_text}

PYTANIE UŻYTKOWNIKA:
{user_query}
"""

    def build(
        self,
        user_query: str,
        context_text: str,
        mode: PromptMode = "strict",
    ) -> str:
        if mode == "strict":
            result = self.STRICT_PROMPT_TEMPLATE.format(
                user_query=user_query, context_text=context_text
            )
        elif mode == "lenient":
            result = self.LENIENT_PROMPT_TEMPLATE.format(
                user_query=user_query, context_text=context_text
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return result
