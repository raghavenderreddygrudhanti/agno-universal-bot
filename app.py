import os
import json
import uuid
from textwrap import dedent
from typing import List
from pydantic import BaseModel, Field

import streamlit as st
from dotenv import load_dotenv

from agno.agent import Agent, RunOutput
from agno.db.sqlite import SqliteDb
from agno.models.openai import OpenAIChat
from agno.tools import tool
from agno.workflow.workflow import Workflow
from agno.workflow.types import StepInput, StepOutput
from agno.workflow.step import Step
from agno.workflow.router import Router
from agno.run import RunContext

from simple_salesforce import Salesforce
from jira import JIRA
from pydantic import BaseModel, Field


# ========================================================
# Environment Setup
# ========================================================
load_dotenv(override=True)

api_key = os.getenv("OPENAI_API_KEY")
db = SqliteDb(db_file="agno.db")
session_id = "rreddy"
john_doe_id = "rreddy@example.com"

st.title("Unified AI Super Bot")
user_request = st.chat_input("Enter your request:")


# ========================================================
# Salesforce & Jira Setup
# ========================================================
def get_salesforce_client():
    return Salesforce(
        username=os.getenv("SALESFORCE_USERNAME"),
        password=os.getenv("SALESFORCE_PASSWORD"),
        security_token=os.getenv("SALESFORCE_SECURITY_TOKEN"),
        domain="login"
    )


@tool
def sf_get_case(email: str):
    sf = get_salesforce_client()
    soql = (
        "SELECT Id, CaseNumber, Status, Subject, Description "
        f"FROM Case WHERE SuppliedEmail = '{email}' "
        "ORDER BY CreatedDate DESC LIMIT 1"
    )
    result = sf.query_all(soql)
    records = result.get("records", [])
    for rec in records:
        rec.pop("attributes", None)
    return records


@tool
def sf_create_case(fields: dict):
    """Create Salesforce case using session state"""
    sf = get_salesforce_client()
    return sf.Case.create(fields)


jira = JIRA(
    server=os.getenv("JIRA_URL"),
    basic_auth=(
        os.getenv("JIRA_EMAIL"),
        os.getenv("JIRA_API_TOKEN")
    ),
)


@tool
def create_jira(fields: dict):
    '''You are an expert in creating the JIra ticket always use the project name as SAM if not supplied'''
    fields["project"] = {"key": "SAM"} 
    fields["issuetype"] = {"name": "Bug"}  # Or Task/Story

    print(fields)
    issue = jira.create_issue(fields)
    return {"issue_key": issue.key}


# ========================================================
# Save User Details Tool
# ========================================================
def save_user_details(run_context: RunContext, name: str, email: str, problem: str):
    run_context.session_state["user_data"] = {"name": name, "email": email}
    run_context.session_state["problem_statement"] = problem
    return f"Saved details for {name}"


# ========================================================
# Agents
# ========================================================
greeting_agent = Agent(
    name="Greeting Agent",
    model=OpenAIChat(id="gpt-4o", api_key=api_key),
    tools=[save_user_details],
    instructions=dedent("""
        You are a friendly assistant whose first job is to collect the user's
        name, email address, and the exact problem they want help with.

        Ask only what is necessary in a natural conversation.
        Once you have the name, email, and problem, confirm politely.
        Use the save_user_details tool to store their details.
        Never mention that you are using a tool or a database.
        Never talk about systems, routes, or workflows.
        Keep the conversation natural and helpful.
    """),
    db=db,
    add_history_to_context=True,
)


salesforce_agent = Agent(
    name="Salesforce Agent",
    model=OpenAIChat(id="gpt-4o", api_key=api_key),
    tools=[sf_get_case, sf_create_case],
    instructions=dedent("""
        You help users with account-related requests such as billing concerns,
        payments, charges, or service-related issues.

        Before creating anything new:
        - Always check whether a previous request already exists.
        - If an existing request is found, respond:
          “You already have an open request. Here is the status…”
          Do not create a new one.

        If no request exists:
        - Create a new support request by getting phone number and email id and problem statement and return the Case ID as Reference ID.
        - Respond in a conversational, human manner.

        Never mention system names, APIs, objects, databases, or tools.
            extract phone number and email id and problem statement and subject from the user and create salesforce case
                        phone number will be SuppliedPhone
                        email id is  SuppliedEmail
                        subject you determin and to Subject
                        description will be problem statement
                        origin is always new
                        Name is SuppliedName


    """),
    db=db,
    add_history_to_context=True,
    user_id=john_doe_id,
    session_id=session_id,
)


jira_agent = Agent(
    name="Jira Agent",
    model=OpenAIChat(id="gpt-4o", api_key=api_key),
    tools=[create_jira],
    instructions=dedent("""
        You assist users with product, application, and technical issues that need follow-up.

Always use the user's first name, last name, email, phone number, and problem description to create a clear, human-friendly summary.

When calling the create_jira tool:
- Always provide only two values: summary and description.
- Both must be plain text.
- Never include any extra fields.
- Always assume the request belongs to Project SAM.
- The create_jira tool will handle project key and issue type automatically.

The create_jira tool expects:
summary: text describing the issue
description: detailed explanation of the problem

Never mention tools, systems, automations, APIs, or technical processes.
Never say “I am creating an issue.” Instead say:
“I’ve created a support request for you.”

Your tone should stay friendly, supportive, and professional.
    """),
    db=db,
    add_history_to_context=True,
    user_id=john_doe_id,
    session_id=session_id,
)


decision_agent = Agent(
    name="Decision Agent",
    model=OpenAIChat(id="gpt-4o", api_key=api_key),
    instructions=dedent("""
        Classify request:
        - If billing, payment, charges, or account-related → {"isSalesforce": true, "isJira": false}
        - If application issue, product request, or technical error → {"isSalesforce": false, "isJira": true}

        Return ONLY JSON. No text outside JSON.
    """),
    db=db,
)


# ========================================================
# Step 1: Greeting Step
# ========================================================
def greeting_collector(step_input: StepInput) -> StepOutput:
    request = step_input.input.get("user_request", "")
    history = step_input.get_workflow_history(num_runs=5)

    # Skip if details already collected
    if history:
        for _, prev_output in history:
            content = str(prev_output.content).lower()
            if "email" in content and "@" in content:
                return StepOutput(content=request)

    response = greeting_agent.run(request)
    return StepOutput(content=response.content)


greeting_step = Step(
    name="greeting_step",
    executor=greeting_collector,
    description="Collect first name, last name, email, and problem"
)


# ========================================================
# Step 2: Router
# ========================================================
def decision_step(step_input: StepInput) -> List[Step]:
    request = step_input.input.get("user_request", "")
    history = step_input.get_workflow_history(num_runs=3)

    context = f"Previous conversation: {history}\n\nCurrent request: {request}"
    response = decision_agent.run(context)

    raw = response.content
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return [salesforce_step]

    is_sf = str(raw.get("isSalesforce")).lower() == "true"
    is_jira = str(raw.get("isJira")).lower() == "true"

    if is_sf:
        return [salesforce_step]
    if is_jira:
        return [jira_step]

    return [salesforce_step]


# ========================================================
# Step 3: Execution Steps
# ========================================================
def salesforce_maker(step_input: StepInput, run_context: RunContext) -> StepOutput:
    request = step_input.input["user_request"]
    history = step_input.get_workflow_history(num_runs=3)

    context = f"History: {history}\n\nRequest: {request}"
    response = salesforce_agent.run(context)
    return StepOutput(content=response.content)


def jira_maker(step_input: StepInput) -> StepOutput:
    request = step_input.input["user_request"]
    history = step_input.get_workflow_history(num_runs=3)

    context = f"History: {history}\n\nRequest: {request}"
    response = jira_agent.run(context)
    return StepOutput(content=response.content)


salesforce_step = Step(
    name="salesforce_step",
    executor=salesforce_maker,
    description="Create support request (billing/account)"
)

jira_step = Step(
    name="jira_step",
    executor=jira_maker,
    description="Create support request (technical/product)"
)


# ========================================================
# Workflow Definition
# ========================================================
unified_workflow = Workflow(
    name="Unified AI Super Bot",
    steps=[
        greeting_step,
        Router(
            name="decision_router",
            selector=decision_step,
            choices=[salesforce_step, jira_step],
        ),
    ],
    db=db,
    add_workflow_history_to_steps=True,
    num_history_runs=5,
    debug_mode=True,
    session_state={
        "user_data": {},
        "problem_statement": ""
    },
)


# ========================================================
# Streamlit UI Session
# ========================================================
if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None

if "current_user_id" not in st.session_state:
    st.session_state.current_user_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ========================================================
# Process User Request
# ========================================================
if user_request:

    # Show user's message
    with st.chat_message("user"):
        st.markdown(user_request)
    st.session_state.messages.append({
        "role": "user",
        "content": user_request
    })

    # First-time session (collecting email)
    if not st.session_state.current_user_id:
        temp_session = f"temp_{uuid.uuid4()}"
        response = unified_workflow.run({"user_request": user_request}, session_id=temp_session)

        session_state = unified_workflow.get_session_state(session_id=temp_session)
        user_email = session_state.get("user_data", {}).get("email")

        if user_email:
            st.session_state.current_user_id = user_email
            st.session_state.current_session_id = user_email

    else:
        response = unified_workflow.run(
            {"user_request": user_request},
            session_id=st.session_state.current_session_id,
            user_id=st.session_state.current_user_id
        )

    # Show assistant response
    with st.chat_message("assistant"):
        st.markdown(response.content)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response.content
    })
