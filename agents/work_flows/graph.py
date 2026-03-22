from langgraph.graph import StateGraph, END

from .planner_agent import planner_agent
from .reviewer_agent import reviewer_agent
from .worker_agent import worker_agent
from .routing_logic import reviewer_router


def build_graph():
    workflow = StateGraph(dict)
    workflow.add_node("planner_agent", planner_agent)
    workflow.add_node("worker_agent", worker_agent)
    workflow.add_node("reviewer_agent", reviewer_agent)
    # workflow.add_node("tool_call_agent", tool_call)
    workflow.set_entry_point("planner_agent")

    workflow.add_edge("planner_agent", "worker_agent")

    # workflow.add_conditional_edges(
    #     "worker_agent",
    #     worker_router,
    #     {"tool_call_agent": "tool_call_agent", "reviewer_agent": "reviewer_agent"},
    # )
    workflow.add_edge("worker_agent", "reviewer_agent")
    workflow.add_conditional_edges(
        "reviewer_agent",
        reviewer_router,
        {
            END: END,
        },
    )
    return workflow
