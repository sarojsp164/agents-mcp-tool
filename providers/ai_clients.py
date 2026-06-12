"""
AI Provider Clients
===================
Wraps OpenAI, Anthropic, and Groq provider calls with a uniform interface.
Triggers:
  - /aibom/llm-validate    : openai, anthropic, groq detected as AI libraries
  - /aibom/ai-targeted-scan: model name strings extracted (gpt-4o, claude-3-5-sonnet-20241022, llama-3.3-70b-versatile)
  - /aibom/api-call-segregation: API endpoint calls segregated by provider
"""

import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

# ── OpenAI ────────────────────────────────────────────────────────────────────
from openai import OpenAI

_openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

OPENAI_MODEL = "gpt-4o"
OPENAI_MINI_MODEL = "gpt-4o-mini"


def openai_chat(prompt: str, system: str = "You are a helpful assistant.", model: str = OPENAI_MODEL) -> str:
    """Call OpenAI chat completions API."""
    response = _openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


def openai_embed(text: str) -> list[float]:
    """Generate embedding via OpenAI text-embedding-3-small."""
    result = _openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return result.data[0].embedding


# ── Anthropic ─────────────────────────────────────────────────────────────────
import anthropic

_anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
ANTHROPIC_HAIKU_MODEL = "claude-3-5-haiku-20241022"


def anthropic_chat(prompt: str, system: str = "You are a helpful assistant.", model: str = ANTHROPIC_MODEL) -> str:
    """Call Anthropic Messages API."""
    message = _anthropic_client.messages.create(
        model=model,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def anthropic_stream(prompt: str, model: str = ANTHROPIC_HAIKU_MODEL):
    """Streaming response from Anthropic claude-3-5-haiku-20241022."""
    with _anthropic_client.messages.stream(
        model=model,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            yield text


# ── Groq ──────────────────────────────────────────────────────────────────────
from groq import Groq

_groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_FAST_MODEL = "llama-3.1-8b-instant"


def groq_chat(prompt: str, system: str = "You are a helpful assistant.", model: str = GROQ_MODEL) -> str:
    """Call Groq chat completions (llama-3.3-70b-versatile)."""
    response = _groq_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.1,
        max_tokens=1024,
    )
    return response.choices[0].message.content
