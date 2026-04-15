TOOLS: list[dict] = []
TOOL_FUNCTIONS: dict = {}


def register(schema: dict, func):
    """Register a tool's schema and implementation."""
    TOOLS.append(schema)
    TOOL_FUNCTIONS[schema["function"]["name"]] = func


# Side-effect imports: each module registers its tool via register()
from smith.tools import noop  # noqa: F401, E402
from smith.tools import web_search  # noqa: F401, E402
from smith.tools import wikipedia  # noqa: F401, E402
from smith.tools import linguistic  # noqa: F401, E402
from smith.tools import expert_lm  # noqa: F401, E402
from smith.tools import language_id  # noqa: F401, E402


def execute_tool(name: str, arguments: dict) -> str:
    """Look up and execute a tool by name.

    RETURNS (str): the result by executing the tool.
    """

    if name not in TOOL_FUNCTIONS:
        return f"Error: unknown tool '{name}'"
    try:
        return TOOL_FUNCTIONS[name](**arguments)
    except Exception as e:
        return f"Error calling {name}: {e}"
