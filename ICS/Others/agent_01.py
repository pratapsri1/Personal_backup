"""
Minimal LangGraph agent that shows where inference happens.

Install:
    pip install langgraph langchain-anthropic langchain-core

Run:
    export ANTHROPIC_API_KEY="your-key"
    python agent.py
"""

import ast
import operator
from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


# ---------------------------------------------------------------
# 1. Tools the agent can call (mock data for the demo)
# ---------------------------------------------------------------
@tool
def get_stock_price(symbol: str) -> str:
    """Return the latest price for a stock symbol, e.g. AAPL."""
    prices = {"AAPL": 230.5, "MSFT": 415.2, "GOOGL": 178.9}
    price = prices.get(symbol.upper())
    return f"{symbol.upper()}: {price}" if price else f"No data for {symbol}"


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic math expression, e.g. '3 * 230.5 + 2 * 415.2'."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Error: {e}"


tools = [get_stock_price, calculator]


# ---------------------------------------------------------------
# 2. Model with tools attached. Calling it = one inference step.
# ---------------------------------------------------------------
llm = ChatAnthropic(model="claude-sonnet-5-5", temperature=0)
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a portfolio assistant. Use tools to get prices and do math. "
        "Never guess prices or arithmetic. Give a short final answer."
    )
)


# ---------------------------------------------------------------
# 3. Graph state: the running list of messages
# ---------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ---------------------------------------------------------------
# 4. Nodes
# ---------------------------------------------------------------
def agent_node(state: AgentState):
    """INFERENCE happens here: the model reads the history and either
    answers or requests one or more tool calls."""
    response = llm_with_tools.invoke([SYSTEM_PROMPT] + state["messages"])
    return {"messages": [response]}


tool_node = ToolNode(tools)  # executes whatever tool calls the model requested


# ---------------------------------------------------------------
# 5. Wire the loop: agent -> (tools -> agent)* -> end
# ---------------------------------------------------------------
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)  # tool call? -> "tools", else END
builder.add_edge("tools", "agent")  # feed tool results back for the next inference

graph = builder.compile()


# ---------------------------------------------------------------
# 6. Run it and watch each step
# ---------------------------------------------------------------
if __name__ == "__main__":
    question = "I own 3 shares of AAPL and 2 of MSFT. What is my total value?"

    inference_calls = 0
    # recursion_limit caps the loop so a runaway agent can't burn budget
    for step in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        config={"recursion_limit": 12},
        stream_mode="updates",
    ):
        for node, update in step.items():
            msg = update["messages"][-1]
            if node == "agent":
                inference_calls += 1
                if msg.tool_calls:
                    print(f"[inference {inference_calls}] model requests tools:")
                    for call in msg.tool_calls:
                        print(f"    {call['name']}({call['args']})")
                else:
                    print(f"[inference {inference_calls}] final answer:\n{msg.content}")
            else:
                print(f"[tool result] {msg.content}")

    print(f"\nTotal inference calls: {inference_calls}")
