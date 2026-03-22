from langgraph.graph import END


def _has_tool_calls(state: dict) -> bool:
    last_message = state.get("last_ai_message")
    tool_calls = getattr(last_message, "tool_calls", []) if last_message else []
    return bool(tool_calls)


def worker_router(state: dict) -> str:
    if _has_tool_calls(state):
        state["tool_caller"] = "worker_agent"
        return "tool_call_agent"
    return "reviewer_agent"


def reviewer_router(state: dict) -> str:
    return END
