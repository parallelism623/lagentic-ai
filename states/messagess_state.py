from langchain.messages import AnyMessage
import operator
from typing_extensions import TypedDict, Annotated


class MessagessState(TypedDict):
    message: Annotated[list[AnyMessage], operator.add]
    llm_calls: int
