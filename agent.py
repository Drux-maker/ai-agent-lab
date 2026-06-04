import ast
import json
import operator
import os
from datetime import datetime, timezone

import anthropic
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
_tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

MODEL = "claude-sonnet-4-6"

TOOLS = [
    {
        "name": "get_time",
        "description": "Returns the current UTC date and time in ISO 8601 format.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "search_web",
        "description": (
            "Search the web for current information using Tavily. "
            "Use for recent events, facts, or anything requiring up-to-date knowledge."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."}
            },
            "required": ["query"],
        },
    },
    {
        "name": "calculator",
        "description": (
            "Evaluate a mathematical expression. "
            "Supports +, -, *, /, ** (power), and parentheses."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Math expression to evaluate, e.g. '(3 + 5) * 2'",
                }
            },
            "required": ["expression"],
        },
    },
]

SYSTEM = [
    {
        "type": "text",
        "text": (
            "You are a helpful assistant with access to three tools: "
            "get_time (current UTC time), search_web (live web search via Tavily), "
            "and calculator (safe math evaluation). "
            "Use the most appropriate tool for each question."
        ),
        "cache_control": {"type": "ephemeral"},
    }
]

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op(_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op(_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def _get_time() -> str:
    return datetime.now(timezone.utc).isoformat()


def _search_web(query: str) -> str:
    results = _tavily.search(query, max_results=3)
    snippets = [
        {"title": r.get("title"), "url": r.get("url"), "content": r.get("content")}
        for r in results.get("results", [])
    ]
    return json.dumps(snippets, ensure_ascii=False)


def _calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


def _run_tool(name: str, tool_input: dict) -> str:
    if name == "get_time":
        return _get_time()
    if name == "search_web":
        return _search_web(tool_input["query"])
    if name == "calculator":
        return _calculator(tool_input["expression"])
    raise ValueError(f"Unknown tool: {name}")


def chat(history: list[dict]) -> str:
    """Send history to Claude, resolve all tool calls, return final text."""
    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=SYSTEM,
            tools=TOOLS,
            messages=history,
        )

        if response.stop_reason == "end_turn":
            return next(
                (b.text for b in response.content if b.type == "text"), ""
            )

        if response.stop_reason == "tool_use":
            history.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    output = _run_tool(block.name, block.input)
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": output,
                        }
                    )
            history.append({"role": "user", "content": results})
            continue

        return ""


def main():
    print("Agent ready (step 02 — get_time, search_web, calculator). Type 'quit' to exit.\n")
    history: list[dict] = []
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            break
        history.append({"role": "user", "content": user_input})
        reply = chat(history)
        history.append({"role": "assistant", "content": reply})
        print(f"Agent: {reply}\n")


if __name__ == "__main__":
    main()
