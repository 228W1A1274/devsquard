"""
llm_client.py
─────────────
Centralised factory for the Groq LLM used by all agents.

CrewAI 1.x uses crewai.LLM (same import as before).
Model string follows the LiteLLM convention: "groq/<model_name>".
API key is read from os.environ["GROQ_API_KEY"].
"""

import os
from crewai import LLM


def get_llm(
    model: str = "openrouter/openai/gpt-oss-120b:free",
    temperature: float = 0.3,
    max_tokens: int = 4096,
) -> LLM:
    """
    Return a CrewAI LLM object backed by Groq.

    Parameters
    ----------
    model       : LiteLLM-format model string
    temperature : 0.0 = deterministic, 1.0 = creative
    max_tokens  : upper bound on response length per agent call

    Returns
    -------
    crewai.LLM
    """
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise EnvironmentError("OPENROUTER_API_KEY is not set.")
    return LLM(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )



# Convenience singleton
default_llm = get_llm()
