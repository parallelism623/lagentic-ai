from agents.main_agent import main_agent


def planner_agent(state: dict) -> dict:
    prompt = f"""You are the PLANNER agent in a multi-agent workflow.
Your job is ONLY to create a clear execution plan for the WORKER agent.

STRICT RULES:
- Do NOT solve the user request.
- Do NOT calculate numbers.
- Do NOT derive formulas or provide final conclusions.
- Do NOT call tools.
- Output planning instructions only.

Your output must be concise and structured exactly like this:
1) Goal
2) Assumptions/inputs needed
3) Step-by-step plan for Worker
4) Validation checklist for Reviewer

User Query: {state["user_query"]}
"""
    response = main_agent.invoke(prompt)
    state["last_ai_message"] = response
    plan = response.content if hasattr(response, "content") else str(response)
    state["plan"] = plan
    return state
