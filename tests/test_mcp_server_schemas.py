from pydantic import ValidationError
from mcp_server.schemas import ToolCallRequest, ToolCallResponse


def test_tool_call_request_defaults_inputs():
    req = ToolCallRequest(tool_name="get_weather")
    assert req.inputs == {}


def test_tool_call_request_rejects_empty_tool_name():
    try:
        ToolCallRequest(tool_name="")
        assert False, "Expected ValidationError for empty tool_name"
    except ValidationError:
        assert True


def test_tool_call_request_rejects_tool_name_too_long():
    too_long = "x" * 65
    try:
        ToolCallRequest(tool_name=too_long)
        assert False, "Expected ValidationError for too-long tool_name"
    except ValidationError:
        assert True


def test_tool_call_response_allows_error_none():
    resp = ToolCallResponse(tool_name="calculate", result="42")
    assert resp.error is None
