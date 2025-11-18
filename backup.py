# Define the research agents

import os
import streamlit as st
from dotenv import load_dotenv
import json

# AGNO
from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.openai import OpenAIChat
from agno.tools import tool
from agno.workflow.workflow import Workflow
from agno.workflow.types import StepInput, StepOutput
from agno.workflow.step import Step
from typing import List
from agno.workflow.router import Router

# Salesforce + Jira
from simple_salesforce import Salesforce
from jira import JIRA
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.hackernews import HackerNewsTools


# Pydantic
from pydantic import BaseModel, Field

load_dotenv(override=True)

api_key = os.getenv("OPENAI_API_KEY")
db = SqliteDb(db_file="agno.db")

hackernews_agent = Agent(
    name="HackerNews Researcher",
    instructions="You are a researcher specializing in finding the latest tech news and discussions from Hacker News. Focus on startup trends, programming topics, and tech industry insights.",
    tools=[HackerNewsTools()],
)

web_agent = Agent(
    name="Web Researcher",
    instructions="You are a comprehensive web researcher. Search across multiple sources including news sites, blogs, and official documentation to gather detailed information.",
    tools=[DuckDuckGoTools()],
)

content_agent = Agent(
    name="Content Publisher",
    instructions="You are a content creator who takes research data and creates engaging, well-structured articles. Format the content with proper headings, bullet points, and clear conclusions.",
)

# Create the research steps
research_hackernews = Step(
    name="research_hackernews",
    agent=hackernews_agent,
    description="Research latest tech trends from Hacker News",
)

research_web = Step(
    name="research_web",
    agent=web_agent,
    description="Comprehensive web research on the topic",
)

publish_content = Step(
    name="publish_content",
    agent=content_agent,
    description="Create and format final content for publication",
)


# Now returns Step(s) to execute
def research_router(step_input: StepInput) -> List[Step]:
    """
    Decide which research method to use based on the input topic.
    Returns a list containing the step(s) to execute.
    """
    # Use the original workflow message if this is the first step
    topic = step_input.previous_step_content or step_input.input or ""
    topic = topic.lower()

    # Check if the topic is tech/startup related - use HackerNews
    tech_keywords = [
        "startup",
        "programming",
        "ai",
        "machine learning",
        "software",
        "developer",
        "coding",
        "tech",
        "silicon valley",
        "venture capital",
        "cryptocurrency",
        "blockchain",
        "open source",
        "github",
    ]



    if any(keyword in topic for keyword in tech_keywords):
        print(f"🔍 Tech topic detected: Using HackerNews research for '{topic}'")
        return [research_hackernews]
    else:
        print(f"🌐 General topic detected: Using web research for '{topic}'")
        return [research_web]
    
def decision_step(step_input: StepInput)-> List[Step]:
    """
    Decide which research method to use based on the input topic.
    Returns a list containing the step(s) to execute.
    """
    request = step_input.input.get("user_request", {})
    response = decision_agent.run(request)

    print("content-------->", response.content)

    # ALWAYS CONVERT JSON STRING → DICT
    raw = response.content
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raise ValueError(f"Invalid JSON from decision agent: {raw}")

    # Normalize values
    is_sf = str(raw.get("isSalesforce")).lower() == "true"

    # Router expects a string return value
    if is_sf:
        return [salesforce_maker]
    else:
         return [jira_maker]
    
# ========================================================
def salesforce_maker(stepinput: StepInput) -> StepOutput:
    print()
    req = stepinput.input["user_request"]
    response = salesforce_agent.run(f"Process this Salesforce request: {req}")
    return StepOutput(output={"response": response.content})


def jira_maker(stepinput: StepInput) -> StepOutput:
    req = stepinput.input["user_request"]
    response = jira_agent.run(f"Process this Jira request: {req}")
    return StepOutput(output={"response": response.content})

# ========================================================
# Salesforce Client
# ========================================================
def get_salesforce_client():
    return Salesforce(
        username=os.getenv("SALESFORCE_USERNAME"),
        password=os.getenv("SALESFORCE_PASSWORD"),
        security_token=os.getenv("SALESFORCE_SECURITY_TOKEN"),
        domain="login"
    )


# ========================================================
# Salesforce Tools
# ========================================================
@tool
def sf_get_case(email: str):
    sf = get_salesforce_client()
    soql = """
        SELECT Id, CaseNumber, Status, Subject, Description
        FROM Case
        WHERE SuppliedEmail = '%s'
        ORDER BY CreatedDate DESC
        LIMIT 1
    """ % email

    result = sf.query_all(soql)
    records = result.get("records", [])
    for rec in records:
        rec.pop("attributes", None)
    return records


@tool
def sf_create_case(fields: dict):
    sf = get_salesforce_client()
    return sf.Case.create(fields)


# ========================================================
# JIRA Tools
# ========================================================
jira = JIRA(
    server=os.getenv("JIRA_URL"),
    basic_auth=(os.getenv("JIRA_EMAIL"), os.getenv("JIRA_API_TOKEN"))
)


@tool
def create_jira(fields: dict):
    issue = jira.create_issue(fields)
    return {"issue_key": issue.key}


# ========================================================
# Agents
# ========================================================
salesforce_agent = Agent(
    name="Salesforce Agent",
    model=OpenAIChat(id="gpt-5", api_key=api_key),
    tools=[sf_get_case, sf_create_case],
    instructions="You handle Salesforce case workflow steps.",
    db=db
)

jira_agent = Agent(
    name="Jira Agent",
    model=OpenAIChat(id="gpt-5", api_key=api_key),
    tools=[create_jira],
    instructions="You create Jira engineering issues.",
    db=db
)

class DecisionOutput(BaseModel):
    isSalesforce: str = Field(description="True if request goes to Salesforce")
    isJira: str = Field(description="True if request goes to Jira")


decision_agent = Agent(
    name="Decision Maker Agent",
    model=OpenAIChat(id="gpt-5", api_key=api_key),
    instructions="""
Classify the user request into Salesforce or Jira.

Return JSON:
{"isSalesforce": true, "isJira": false}
OR
{"isSalesforce": false, "isJira": true}
""",
    db=db,
    output_model=None   # FIXED ERROR
)

welcome_agent = Agent(
    name="Welcome Agent",
    model=OpenAIChat(id="gpt-5", api_key=api_key),
    instructions="""
Greet user and get there details like first name and last name and email be conversational
""",
    db=db,
    output_model=None   # FIXED ERROR
)




workflow = Workflow(
    name="Intelligent Research Workflow",
    description="Automatically selects the best research method based on topic, then publishes content",
    steps=[
        Router(
            name="research_strategy_router",
            selector=decision_step,
            choices=[salesforce_maker, jira_maker],
            description="Intelligently selects research method based on topic",
        )
    ],
)

if __name__ == "__main__":
    workflow.print_response(input={'user_request':"Billing Issue"}
    )