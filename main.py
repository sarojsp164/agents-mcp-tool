"""
PrismAIBOM Demo Service
========================
FastAPI application combining:
  - AI provider calls  (OpenAI, Anthropic, Groq)
  - CrewAI multi-agent crews  (research + analysis)
  - MCP tool server            (FastMCP with 5 registered tools)
  - FastAPI REST endpoints     (/chat, /research, /analyse, /summarise, /models)

This repository is designed as a comprehensive demo target for PrismAIBOM discovery.
Every AIBOM pipeline stage should produce detections:

  Stage                         | Expected Detection
  ------------------------------|------------------------------------------
  LLM Validate                  | crewai, openai, anthropic, groq, fastmcp
  LLM Categorise                | agentic (crewai), llm_sdk (openai/anthropic/groq)
  AI Branch Trace               | All files under agents/, providers/, mcp_tools/
  AI Targeted Scan              | gpt-4o, claude-3-5-sonnet-20241022, llama-3.3-70b-versatile
  Frameworks Detected           | CrewAI, OpenAI SDK, Anthropic SDK
  Agentic Assets                | researcher, writer, reviewer, data_analyst, insights_specialist
  MCP Detection                 | summarise, research_topic, classify_intent, generate_code, analyse_sentiment, translate
  API Call Segregation          | openai.com, anthropic.com, groq.com endpoints
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from api.routes import router

load_dotenv()

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="PrismAIBOM Demo Service",
    description=(
        "A demo service combining CrewAI agents, OpenAI/Anthropic/Groq provider calls, "
        "and a FastMCP server — designed to exercise all PrismAIBOM discovery endpoints."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register routes ───────────────────────────────────────────────────────────

app.include_router(router, prefix="/api/v1")


# ── Startup event ─────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    print("PrismAIBOM Demo Service started.")
    print("Swagger UI: http://localhost:8000/docs")
    print("MCP Server: run `python mcp_tools/server.py` separately for STDIO transport.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
