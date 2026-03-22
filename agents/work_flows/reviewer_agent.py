from agents.main_agent import main_agent


async def reviewer_agent(state: dict) -> dict:
    state["reviewer_calls"] = state.get("reviewer_calls", 0) + 1
    prompt = f"""You are a strict reviewer agent in a multi-agent AI system.
    Your job is to critically evaluate the following response to the user's query.
    User Query: {state["user_query"]}
    Draft Response:
    {state["draft_response"]}
    Evaluate the response against ALL of the following criteria:
    1. Does it include CONCRETE examples (not vague generalities)?
    2. Does it cover TRADEOFFS and limitations honestly?
    3. Is it CLEAR and well-structured (with sections/headers if appropriate)?
    4. Does it provide ACTIONABLE recommendations the user can act on?
    5. Is it COMPLETE — does it actually answer everything the user asked?
    If the response meets all 5 criteria well, respond with:
    decision: approve
    reason: Brief explanation of why it is approved.
    If ANY criterion is not met, respond with:
    decision: revise
    reason: Specific, detailed explanation of exactly what needs to be improved.
    Respond ONLY in the format above. Do not write anything else."""
    response = await main_agent.ainvoke(prompt)
    state["last_ai_message"] = response
    raw_output = (
        response.content.strip()
        if hasattr(response, "content")
        else str(response).strip()
    )
    decision = "approve" if "decision: approve" in raw_output.lower() else "revise"
    reason_line = next(
        (
            line
            for line in raw_output.splitlines()
            if line.lower().startswith("reason:")
        ),
        "",
    )
    reason = (
        reason_line.replace("reason:", "").replace("Reason:", "").strip()
        if reason_line
        else ""
    )
    state["review_decision"] = decision
    state["review_reason"] = reason
    return state
