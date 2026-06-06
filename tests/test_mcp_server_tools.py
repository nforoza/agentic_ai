from mcp_server.tools import calculate, get_weather


def test_get_weather_stub():
    assert get_weather("Madrid") == "Weather in Madrid is sunny"


def test_get_weather_different_city():
    assert get_weather("London") == "Weather in London is sunny"


def test_calculate_valid_addition():
    assert calculate("2+3") == "5"


def test_calculate_valid_multiplication():
    assert calculate("2*3*4") == "24"


def test_calculate_valid_complex_expression():
    assert calculate("2+3*4") == "14"


def test_calculate_division():
    result = calculate("10/2")
    assert result == "5.0"


def test_calculate_subtraction():
    assert calculate("10-3") == "7"


def test_calculate_missing_arguments():
    result = calculate("5")
    assert result == "5"


def test_calculate_rejects_unsafe_expression():
    out = calculate("__import__('os').system('echo nope')")
    assert out.startswith("Error:")


def test_calculate_rejects_variable_access():
    out = calculate("x + 1")
    assert out.startswith("Error:")


def test_calculate_rejects_function_call():
    out = calculate("len([1,2,3])")
    assert out.startswith("Error:")


