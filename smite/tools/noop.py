from script.tools import register


def noop(query: str) -> str:
    return f"NoOp result for {query}"


register(
    schema={
        "type": "function",
        "function": {
            "name": "my_tool",
            "description": "Does something useful.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The query"},
                },
                "required": ["query"],
            },
        },
    },
    func=noop,
)
