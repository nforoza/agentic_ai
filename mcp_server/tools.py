import inspect

_TYPE_MAP = {str: "string", int: "integer", float: "number", bool: "boolean"}


def get_tool_schema(fn) -> dict:
    hints = fn.__annotations__
    sig = inspect.signature(fn)
    properties = {}
    required = []
    for param_name, param in sig.parameters.items():
        json_type = _TYPE_MAP.get(hints.get(param_name), "string")
        properties[param_name] = {"type": json_type}
        if param.default is inspect.Parameter.empty:
            required.append(param_name)
    return {"type": "object", "properties": properties, "required": required}


def get_weather(city: str) -> str:
    """Get the current weather for a city. Input: city (str)."""
    # stub replace with real implementation
    return f"Weather in {city} is sunny"


def calculate(expression: str) -> str:
    """Evaluate a safe arithmetic expression. Input: expression (str), e.g. '2 + 2'."""
    import ast, operator
    ops = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}
    # safe eval - no exec() , no eval() on raw strings
    try:
        tree = ast.parse(expression, mode="eval")
        # walk the AST — only allow numbers and safe ops
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Expression, ast.BinOp,
                                     ast.Constant, *ops.keys())):
                raise ValueError("Unsafe expression")
        result = eval(compile(tree, "", "eval"))  # pylint: disable=W0123 # noqa: S307
        return str(result)
    except ValueError as e:
        return f"Error: {e}"


TOOLS = {"get_weather": get_weather, "calculate": calculate}
