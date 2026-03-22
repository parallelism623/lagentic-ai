from agents.main_agent import main_agent


async def worker_agent(state: dict) -> dict:
    state["worker_calls"] = state.get("worker_calls", 0) + 1
    feedback = state.get("review_reason", "")
    prompt = f"""You are a worker agent in a multi-agent AI system.
    Your job is to generate a comprehensive, detailed, and high-quality response 
    to the user's query, following the plan provided.
    User Query: {state["user_query"]}
    Plan to follow:
    {state["plan"]}
    Previous Reviewer Feedback (if any):
    {feedback if feedback else "No previous feedback. This is your first attempt."}
    Instructions:
    - If you need a tool, return ONLY the tool call with valid arguments.
    - Do not include explanation text together with a tool call.
    - If no tool is needed, return a normal text response."""

    try:
        response = await main_agent.ainvoke(prompt)
    except Exception as error:
        if "tool_use_failed" in str(error):
            response = await main_agent.ainvoke(prompt)
        else:
            raise

    state["last_ai_message"] = response
    draft_response = response.content if hasattr(response, "content") else str(response)
    state["draft_response"] = draft_response
    return state
