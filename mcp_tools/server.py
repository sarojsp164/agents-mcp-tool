"""
MCP Tool Server — FastMCP
==========================
Registers tools that AI assistants (Claude Desktop, Cursor, etc.) can invoke.
Triggers:
  - /aibom/mcp-detection: FastMCP server definition with named tools,
                          descriptions, and input schemas detected
"""

import os
import json
import httpx
from typing import Optional
from fastmcp import FastMCP
from providers.ai_clients import openai_chat, anthropic_chat, groq_chat, OPENAI_MODEL

# ── MCP Server instance ────────────────────────────────────────────────────────

mcp = FastMCP(
    name="PrismDemoMCPServer",
    description="Demo MCP server exposing research, summarise, and analysis tools.",
)


# ── Tool: summarise ────────────────────────────────────────────────────────────

@mcp.tool()
def summarise(text: str, max_words: int = 150) -> str:
    """
    Summarise a long piece of text into concise bullet points.

    Args:
        text: The text to summarise.
        max_words: Maximum word count for the summary (default: 150).

    Returns:
        A bullet-point summary of the text.
    """
    prompt = (
        f"Summarise the following text in at most {max_words} words using bullet points:\n\n{text}"
    )
    return openai_chat(prompt=prompt, model=OPENAI_MODEL)


# ── Tool: research_topic ───────────────────────────────────────────────────────

@mcp.tool()
def research_topic(topic: str, depth: str = "overview") -> str:
    """
    Research a given topic and return a structured report.

    Args:
        topic: The topic to research.
        depth: Research depth — 'overview', 'detailed', or 'deep_dive'.

    Returns:
        A structured research report.
    """
    system = (
        "You are a research assistant. Provide accurate, well-structured information. "
        "Use headings, bullet points, and cite your reasoning clearly."
    )
    depth_instruction = {
        "overview":   "Provide a 200-word high-level overview.",
        "detailed":   "Provide a 500-word detailed analysis with subtopics.",
        "deep_dive":  "Provide a comprehensive 800-word deep dive with examples and references.",
    }.get(depth, "Provide a 200-word overview.")

    prompt = f"{depth_instruction}\n\nTopic: {topic}"
    return anthropic_chat(prompt=prompt)


# ── Tool: classify_intent ──────────────────────────────────────────────────────

@mcp.tool()
def classify_intent(user_message: str) -> dict:
    """
    Classify the intent of a user message into predefined categories.

    Args:
        user_message: The message to classify.

    Returns:
        A dict with 'intent', 'confidence', and 'sub_intent' fields.
    """
    system = (
        "You are an intent classification system. "
        "Respond ONLY with valid JSON: "
        '{"intent": "<category>", "confidence": <0.0-1.0>, "sub_intent": "<optional>"}'
        "\nCategories: question, command, complaint, feedback, other."
    )
    raw = groq_chat(prompt=user_message, system=system)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"intent": "other", "confidence": 0.5, "sub_intent": None}


# ── Tool: generate_code ───────────────────────────────────────────────────────

@mcp.tool()
def generate_code(task_description: str, language: str = "python") -> str:
    """
    Generate a code snippet for a given task description.

    Args:
        task_description: Plain-English description of what the code should do.
        language: Programming language (default: python).

    Returns:
        A code snippet implementing the described functionality.
    """
    prompt = (
        f"Write clean, production-ready {language} code for the following task:\n\n"
        f"{task_description}\n\n"
        "Include docstrings and type hints. Do not include explanation outside the code block."
    )
    return openai_chat(prompt=prompt, model=OPENAI_MODEL)


# ── Tool: analyse_sentiment ────────────────────────────────────────────────────

@mcp.tool()
def analyse_sentiment(text: str) -> dict:
    """
    Analyse the sentiment and emotional tone of a piece of text.

    Args:
        text: The text to analyse.

    Returns:
        A dict with 'sentiment' (positive/negative/neutral), 'score', and 'emotions' list.
    """
    system = (
        "You are a sentiment analysis engine. "
        "Respond ONLY with valid JSON: "
        '{"sentiment": "<positive|negative|neutral>", "score": <-1.0 to 1.0>, '
        '"emotions": ["<emotion1>", "<emotion2>"]}'
    )
    raw = groq_chat(prompt=text, system=system)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"sentiment": "neutral", "score": 0.0, "emotions": []}


# ── Tool: translate ───────────────────────────────────────────────────────────

@mcp.tool()
def translate(text: str, target_language: str) -> str:
    """
    Translate text into a target language.

    Args:
        text: The source text to translate.
        target_language: The target language (e.g. 'Spanish', 'French', 'Japanese').

    Returns:
        The translated text.
    """
    prompt = f"Translate the following text to {target_language}. Return only the translation:\n\n{text}"
    return openai_chat(prompt=prompt, model="gpt-4o-mini")


if __name__ == "__main__":
    mcp.run(transport="stdio")
