"""
Research Crew — CrewAI Multi-Agent Setup
=========================================
Defines Agent, Task, and Crew for an AI-powered research pipeline.
Triggers:
  - /aibom/llm-validate      : crewai detected as AI / agentic library
  - /aibom/llm-categorize    : crewai → category = agentic
  - /aibom/agentic-assets    : Agent, Task, Crew definitions extracted with
                               role, goal, backstory, description metavariables
"""

import os
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool
from providers.ai_clients import OPENAI_MODEL


# ── Tool definitions ──────────────────────────────────────────────────────────

class WebResearchTool(BaseTool):
    name: str = "web_research"
    description: str = "Search the web for up-to-date information on any topic."

    def _run(self, query: str) -> str:
        return f"[WebResearchTool] Simulated search results for: {query}"


class SummaryTool(BaseTool):
    name: str = "summarise"
    description: str = "Summarise long text into concise bullet points."

    def _run(self, text: str) -> str:
        return f"[SummaryTool] Summary of provided text (length={len(text)})."


# ── Agents ────────────────────────────────────────────────────────────────────

researcher = Agent(
    role="Senior Research Analyst",
    goal="Gather comprehensive, accurate information on the given topic using web research.",
    backstory=(
        "You are a seasoned research analyst with 15 years of experience distilling "
        "complex topics into actionable intelligence. You excel at finding authoritative "
        "sources, cross-referencing data points, and presenting findings clearly."
    ),
    tools=[WebResearchTool()],
    llm=f"openai/{OPENAI_MODEL}",
    verbose=True,
    allow_delegation=False,
)

writer = Agent(
    role="Technical Content Writer",
    goal="Transform research findings into a well-structured, engaging report.",
    backstory=(
        "You are a skilled technical writer who has authored dozens of industry reports "
        "and white papers. You understand how to present complex AI and technology topics "
        "for a mixed audience of engineers and executives."
    ),
    tools=[SummaryTool()],
    llm=f"openai/{OPENAI_MODEL}",
    verbose=True,
    allow_delegation=False,
)

reviewer = Agent(
    role="Quality Assurance Reviewer",
    goal="Verify factual accuracy and ensure the report meets professional standards.",
    backstory=(
        "You are a meticulous QA reviewer with a background in academic publishing. "
        "You check for logical consistency, factual correctness, and clarity of expression."
    ),
    tools=[],
    llm=f"openai/{OPENAI_MODEL}",
    verbose=True,
    allow_delegation=False,
)


# ── Tasks ─────────────────────────────────────────────────────────────────────

research_task = Task(
    description=(
        "Conduct in-depth research on the topic: {topic}. "
        "Identify key trends, major players, recent developments, and future outlook. "
        "Cite at least five distinct sources."
    ),
    expected_output="A structured research brief with sections: Overview, Key Trends, Major Players, Recent News, Outlook.",
    agent=researcher,
)

writing_task = Task(
    description=(
        "Using the research brief produced by the researcher, write a 600-800 word "
        "professional report on {topic}. Use clear headings, bullet points where appropriate, "
        "and maintain a neutral, authoritative tone."
    ),
    expected_output="A complete professional report in Markdown format.",
    agent=writer,
    context=[research_task],
)

review_task = Task(
    description=(
        "Review the drafted report for factual accuracy, completeness, and professional tone. "
        "Provide a short review note listing any corrections and confirm the final version."
    ),
    expected_output="A review note with corrections (if any) and a PASS / FAIL verdict.",
    agent=reviewer,
    context=[writing_task],
)


# ── Crew ──────────────────────────────────────────────────────────────────────

research_crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, writing_task, review_task],
    process=Process.sequential,
    verbose=True,
)


def run_research(topic: str) -> dict:
    """Entry point: kick off the research crew for a given topic."""
    result = research_crew.kickoff(inputs={"topic": topic})
    return {
        "topic": topic,
        "report": str(result),
        "agents_used": [a.role for a in research_crew.agents],
        "tasks_completed": len(research_crew.tasks),
    }
