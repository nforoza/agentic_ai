from pydantic import BaseModel, Field
from typing import Any

class ToolCallRequest(BaseModel):
    tool_name: str = Field(..., min_length=1,max_length=64,description="The name of the tool to call")
    inputs: dict[str, Any] = Field(default_factory=dict)

class ToolCallResponse(BaseModel):
    tool_name: str = Field(..., min_length=1,max_length=64,description="The name of the tool called")
    result: Any = Field(..., description="The result of the tool call")
    error: str | None = None