import os
import json
from datetime import datetime, timezone

import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

MODEL = "claude-sonnet-4-6"

TOOLS = [
    {
        "name": "get_time",
        "description": "Returns the current UTC date and time in ISO 8601 format.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    }
]

SYSTEM = [
    {
        "type": "text",
        "text": (
            "You are a helpful assistant. "
            "Use the get_time tool whenever the user asks about the current time or date."
        ),
        "cache_control": {"type": "ephemeral"},
    }
]


def _get_time() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_tool(name: str, tool_input: dict) -> str:
    if name == "get_time":
        return _get_time()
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
    print("Agent ready (step 01 — get_time). Type 'quit' to exit.\n")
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
