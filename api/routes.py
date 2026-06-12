"""
FastAPI Route Definitions
==========================
All API routes for the demo service.
Triggers:
  - /aibom/files + /aibom/code-tokens : discovered as Python source files
  - /aibom/api-call-segregation        : AI provider HTTP calls detected
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Optional

from providers.ai_clients import openai_chat, anthropic_chat, groq_chat
from agents.research_crew import run_research
from agents.analysis_crew import run_analysis

router = APIRouter()


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    provider: str = "openai"          # openai | anthropic | groq
    model: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    provider: str
    model_used: str


class ResearchRequest(BaseModel):
    topic: str


class AnalysisRequest(BaseModel):
    dataset_description: str
    business_context: str


class SummariseRequest(BaseModel):
    text: str
    max_words: int = 150


# ── Chat endpoint ─────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse, summary="Single-turn chat with a provider")
async def chat(req: ChatRequest):
    """
    Send a message to a chosen AI provider and receive a reply.
    Supported providers: openai, anthropic, groq.
    """
    provider = req.provider.lower()

    if provider == "openai":
        model = req.model or "gpt-4o"
        reply = openai_chat(prompt=req.message, model=model)
    elif provider == "anthropic":
        model = req.model or "claude-3-5-sonnet-20241022"
        reply = anthropic_chat(prompt=req.message, model=model)
    elif provider == "groq":
        model = req.model or "llama-3.3-70b-versatile"
        reply = groq_chat(prompt=req.message, model=model)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown provider: {provider}")

    return ChatResponse(reply=reply, provider=provider, model_used=model)


# ── Research crew endpoint ────────────────────────────────────────────────────

@router.post("/research", summary="Run CrewAI research pipeline on a topic")
async def research(req: ResearchRequest):
    """
    Kick off a multi-agent CrewAI research crew for the requested topic.
    Returns the completed report and crew metadata.
    """
    try:
        result = run_research(topic=req.topic)
        return {"status": "completed", "result": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Analysis crew endpoint ────────────────────────────────────────────────────

@router.post("/analyse", summary="Run CrewAI analysis pipeline on a dataset")
async def analyse(req: AnalysisRequest):
    """
    Kick off a hierarchical CrewAI analysis crew.
    Returns insights and strategic recommendations.
    """
    try:
        result = run_analysis(
            dataset_description=req.dataset_description,
            business_context=req.business_context,
        )
        return {"status": "completed", "result": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Summarise endpoint ────────────────────────────────────────────────────────

@router.post("/summarise", summary="Summarise text via OpenAI gpt-4o-mini")
async def summarise(req: SummariseRequest):
    """
    Summarise any text into concise bullet points using OpenAI gpt-4o-mini.
    """
    reply = openai_chat(
        prompt=f"Summarise in {req.max_words} words:\n\n{req.text}",
        model="gpt-4o-mini",
    )
    return {"summary": reply, "model": "gpt-4o-mini"}


# ── Health endpoint ───────────────────────────────────────────────────────────

@router.get("/health", summary="Health check")
async def health():
    """Returns service status."""
    return {"status": "ok", "service": "prism-demo-api"}


# ── Models info endpoint ──────────────────────────────────────────────────────

@router.get("/models", summary="List available AI models per provider")
async def list_models():
    """Returns available model identifiers for each provider."""
    return {
        "openai":    ["gpt-4o", "gpt-4o-mini", "text-embedding-3-small"],
        "anthropic": ["claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022"],
        "groq":      ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
    }
