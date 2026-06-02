"""
Generator — uses an LLM to synthesize an answer from retrieved context chunks.
Supports Anthropic Claude (default) with a clean interface for swapping providers.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import anthropic

from minirag.vectorstore import SearchResult

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-haiku-4-5-20251001"  # Fast and cheap; swap to opus for quality

SYSTEM_PROMPT = """\
You are a precise question-answering assistant. You receive a question and a set of
context excerpts retrieved from a knowledge base. Your job is to answer the question
using ONLY the provided context. If the context does not contain enough information
to answer, say so clearly — do not hallucinate.

Rules:
- Be concise and direct.
- Quote or cite the relevant context when useful.
- If multiple excerpts are relevant, synthesize them.
- Never make up facts not present in the context.
"""


class Generator:
    """Generates answers by combining retrieved context with an LLM.

    Args:
        model: Anthropic model identifier.
        api_key: Anthropic API key (falls back to ANTHROPIC_API_KEY env var).
        max_tokens: Maximum tokens in the generated response.
        temperature: Sampling temperature (0 = deterministic).

    Example:
        >>> gen = Generator()
        >>> answer = gen.generate("What is FAISS?", search_results)
        >>> print(answer)
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def generate(
        self,
        query: str,
        results: List[SearchResult],
        top_k: int = 5,
    ) -> str:
        """Generate an answer grounded in retrieved context.

        Args:
            query: The original user question.
            results: SearchResults from the Retriever.
            top_k: How many top results to include in the prompt.

        Returns:
            Answer string from the LLM.
        """
        context_block = self._build_context(results[:top_k])
        user_message = f"Context:\n{context_block}\n\nQuestion: {query}"

        logger.debug("Calling %s with %d context chunks", self.model, len(results[:top_k]))

        message = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        return message.content[0].text.strip()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_context(self, results: List[SearchResult]) -> str:
        """Format search results into a numbered context block."""
        if not results:
            return "(No relevant context found.)"
        lines = []
        for i, result in enumerate(results, 1):
            score_pct = f"{result.score * 100:.1f}%"
            lines.append(f"[{i}] (relevance: {score_pct})\n{result.document.text}")
        return "\n\n".join(lines)
