from smith.tools import register


def noop(query: str) -> str:
    return f"NoOp result for {query}"


register(
    schema={
        "type": "function",
        "function": {
            "name": "noop",
            "description": "An example tool for testing. Not really useful.",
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
