"""
Analysis Crew — CrewAI Hierarchical Pipeline
==============================================
A second crew demonstrating hierarchical process and Anthropic provider.
Triggers:
  - /aibom/agentic-assets: additional Agent/Task/Crew definitions with
                            different roles/goals/backstories
"""

import os
from crewai import Agent, Task, Crew, Process
from providers.ai_clients import ANTHROPIC_MODEL

# ── Agents ────────────────────────────────────────────────────────────────────

data_analyst = Agent(
    role="Data Analyst",
    goal="Analyse structured data and extract meaningful statistical insights.",
    backstory=(
        "You are a quantitative analyst with expertise in data science and statistics. "
        "You transform raw numbers into clear, actionable business intelligence."
    ),
    llm=f"anthropic/{ANTHROPIC_MODEL}",
    verbose=True,
    allow_delegation=True,
)

insights_specialist = Agent(
    role="Business Insights Specialist",
    goal="Translate data analysis into strategic business recommendations.",
    backstory=(
        "You bridge the gap between raw data and executive decision-making. "
        "With a background in strategy consulting, you craft narratives that "
        "resonate with senior leadership."
    ),
    llm=f"anthropic/{ANTHROPIC_MODEL}",
    verbose=True,
    allow_delegation=False,
)

manager_agent = Agent(
    role="Analysis Manager",
    goal="Orchestrate the analysis pipeline and ensure quality outputs from all specialists.",
    backstory=(
        "You are an experienced AI project manager who coordinates specialist agents, "
        "delegates appropriately, and synthesises their outputs into a coherent final deliverable."
    ),
    llm=f"anthropic/{ANTHROPIC_MODEL}",
    verbose=True,
    allow_delegation=True,
)

# ── Tasks ─────────────────────────────────────────────────────────────────────

analyse_task = Task(
    description=(
        "Analyse the provided dataset: {dataset_description}. "
        "Identify key statistics, outliers, trends, and correlations. "
        "Produce a data analysis summary with tables and key metrics."
    ),
    expected_output="Data analysis summary: statistics, trends, correlations, outliers.",
    agent=data_analyst,
)

insights_task = Task(
    description=(
        "Based on the data analysis, generate 3–5 strategic business recommendations "
        "for {business_context}. Each recommendation should include: insight, evidence, "
        "proposed action, and expected impact."
    ),
    expected_output="Strategic recommendations report with evidence and proposed actions.",
    agent=insights_specialist,
    context=[analyse_task],
)

# ── Crew ──────────────────────────────────────────────────────────────────────

analysis_crew = Crew(
    agents=[data_analyst, insights_specialist, manager_agent],
    tasks=[analyse_task, insights_task],
    process=Process.hierarchical,
    manager_agent=manager_agent,
    verbose=True,
)


def run_analysis(dataset_description: str, business_context: str) -> dict:
    """Run the analysis crew."""
    result = analysis_crew.kickoff(inputs={
        "dataset_description": dataset_description,
        "business_context": business_context,
    })
    return {
        "analysis": str(result),
        "agents_used": [a.role for a in analysis_crew.agents],
    }
