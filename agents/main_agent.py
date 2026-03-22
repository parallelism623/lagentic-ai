import os
from typing import Any
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from agents.tools.user_define_tools import tools_registry


class MainAgent:
    def __init__(self, tools=None):
        tools = tools or []
        self.tools = tools
        self.agent = self._create_agent(tools)

    def invoke(self, prompt: str | dict[str, Any]) -> Any:
        payload = self._normalize_input(prompt)
        response = self.agent.invoke(payload)
        return self._normalize_output(response)

    async def ainvoke(self, prompt: str | dict[str, Any]):
        payload = self._normalize_input(prompt)
        response = await self.agent.ainvoke(payload)
        return self._normalize_output(response)

    def _create_agent(self, tools=None):
        tools = tools or []
        api_key = os.getenv("GROQ_API_KEY")
        model = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=api_key,
        )
        agent = create_agent(name="main_agent", tools=tools, model=model)
        return agent

    def _normalize_input(self, prompt: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(prompt, dict):
            return prompt
        return {"messages": [{"role": "user", "content": prompt}]}

    def _normalize_output(self, response: Any) -> Any:
        if isinstance(response, dict):
            messages = response.get("messages", [])
            if messages:
                return messages[-1]
        return response


main_agent = MainAgent(tools_registry)
