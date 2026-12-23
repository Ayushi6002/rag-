"""Prompt-injection-safe RAG generation package."""

from rag.generation.generator import GenerationResult, RAGGenerator
from rag.generation.prompts import build_system_prompt, build_user_prompt

__all__ = [
    "GenerationResult",
    "RAGGenerator",
    "build_system_prompt",
    "build_user_prompt",
]
