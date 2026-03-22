from typing import Any
from langchain.messages import ToolMessage


class UserDefinedToolCaller:
    def __init__(self, tool_registry: Any):
        self.tool_registry = tool_registry

    def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        last_message = self._get_last_message(state)
        tool_calls = self._extract_tool_calls(last_message)

        if not tool_calls:
            state["tool_results"] = []
            state["tool_calls_executed"] = state.get("tool_calls_executed", 0)
            return state

        executed_messages: list[ToolMessage] = []
        for call in tool_calls:
            executed_messages.append(self._execute_single_tool_call(call))

        state["tool_results"] = executed_messages
        state["tool_calls_executed"] = state.get("tool_calls_executed", 0) + len(
            executed_messages
        )

        self._append_tool_results_to_draft(state, executed_messages)
        self._append_messages_to_state(state, executed_messages)
        return state

    def _get_last_message(self, state: dict[str, Any]) -> Any:
        last_message = state.get("last_ai_message")
        if last_message is not None:
            return last_message

        messages = state.get("messages", [])
        return messages[-1] if messages else None

    def _extract_tool_calls(self, message: Any) -> list[Any]:
        if message is None:
            return []
        return list(getattr(message, "tool_calls", []) or [])

    def _execute_single_tool_call(self, call: Any) -> ToolMessage:
        tool_name = self._read_call_field(call, "name")
        tool_args = self._read_call_field(call, "args", {})
        tool_call_id = self._read_call_field(call, "id", "")

        tool = self.tool_registry.get(tool_name)
        if tool is None:
            observation = f"Tool '{tool_name}' not found"
        else:
            try:
                observation = tool.invoke(tool_args)
            except Exception as error:
                observation = f"Tool '{tool_name}' failed: {error}"

        return ToolMessage(content=str(observation), tool_call_id=tool_call_id)

    def _read_call_field(self, call: Any, field: str, default: Any = None) -> Any:
        if hasattr(call, "get"):
            return call.get(field, default)
        return getattr(call, field, default)

    def _append_tool_results_to_draft(
        self, state: dict[str, Any], executed_messages: list[ToolMessage]
    ) -> None:
        tool_result_lines = [
            f"- [{message.tool_call_id}] {message.content}"
            for message in executed_messages
        ]
        tool_result_text = "\n".join(tool_result_lines)

        previous_draft = str(state.get("draft_response", "")).strip()
        if previous_draft:
            state["draft_response"] = (
                f"{previous_draft}\n\nTool call results:\n{tool_result_text}"
            )
            return

        state["draft_response"] = f"Tool call results:\n{tool_result_text}"

    def _append_messages_to_state(
        self, state: dict[str, Any], executed_messages: list[ToolMessage]
    ) -> None:
        if "messages" in state:
            state["messages"] = state.get("messages", []) + executed_messages



