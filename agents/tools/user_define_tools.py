from langchain.tools import tool


@tool
def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`

    Args:
        a (int): first number
        b (int): second number

    """
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add `a` and `b`

    Args:
        a (int): first number
        b (int): second number

    """
    return a + b


@tool
def divide(a: float, b: float) -> float:
    """Devide `a` by `b`

    Args:
        a (int): first number
        b (int): second number

    """
    if b == 0:
        return float("inf")
    return a / b


tools_registry = [add, multiply, divide]
tools_by_name = {t.name: t for t in tools_registry}
