"""
Interactive LangGraph agent with conversation memory.

Install:
    pip install langgraph langchain-anthropic langchain-core

Run:
    export ANTHROPIC_API_KEY="your-key"
    python agent.py

Type a question and press Enter. Type 'exit' to quit.
"""

import ast
import operator
from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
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
        "Never guess prices or arithmetic. Use earlier messages in the "
        "conversation when the user refers to them (for example 'that total' "
        "or 'the same shares'). Give short answers."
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
    """INFERENCE happens here: the model reads the full history
    (all earlier turns included) and either answers or requests tools."""
    response = llm_with_tools.invoke([SYSTEM_PROMPT] + state["messages"])
    return {"messages": [response]}


tool_node = ToolNode(tools)


# ---------------------------------------------------------------
# 5. Wire the loop and attach memory
# ---------------------------------------------------------------
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

# The checkpointer saves the state after every step, keyed by thread_id.
# Next turn with the same thread_id starts from the saved messages.
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


# ---------------------------------------------------------------
# 6. Chat loop: read input, run the agent, print, repeat
# ---------------------------------------------------------------
def run_turn(user_text: str, config: dict) -> int:
    """Send one user message through the graph. Returns inference calls used."""
    inference_calls = 0
    try:
        for step in graph.stream(
            {"messages": [HumanMessage(content=user_text)]},
            config=config,
            stream_mode="updates",
        ):
            for node, update in step.items():
                if node == "agent":
                    msg = update["messages"][-1]
                    inference_calls += 1
                    if msg.tool_calls:
                        for call in msg.tool_calls:
                            print(f"  [tool request] {call['name']}({call['args']})")
                    else:
                        print(f"\nAgent: {msg.content}\n")
                else:
                    for tool_msg in update["messages"]:
                        print(f"  [tool result] {tool_msg.content}")
    except GraphRecursionError:
        print("\nAgent took too many steps and was stopped. Try a simpler request.\n")
    return inference_calls


def main():
    # Same thread_id = same conversation. Use a new id to start fresh.
    # recursion_limit applies to each turn separately.
    config = {"configurable": {"thread_id": "session-1"}, "recursion_limit": 12}

    print("Portfolio assistant. Ask a question, or type 'exit' to quit.\n")
    total_inference = 0

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            break

        total_inference += run_turn(user_text, config)

    print(f"\nGoodbye. Total inference calls this session: {total_inference}")


if __name__ == "__main__":
    main()
