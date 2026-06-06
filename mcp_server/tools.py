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
