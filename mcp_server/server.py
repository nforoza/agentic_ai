import os
from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.security import APIKeyHeader
from mcp_server.schemas import ToolCallRequest, ToolCallResponse
from mcp_server.tools import TOOLS

app = FastAPI(title="MCP Server")

API_KEY_HEADER = APIKeyHeader(name="X-API-Key")

def verify_api_key(key:str = Security(API_KEY_HEADER)):
    expected = os.environ.get("MCP_API_KEY") # loaded from .env
    if key != expected:
        raise HTTPException(status_code=403, detail="Forbidden")

@app.get("/")
def read_root():
    return {"message": "Running MCP Server"}

@app.get("/tools")
def list_tools():
    return [{"name": name, "description": fn.__doc__ or ""} for name, fn in TOOLS.items()]

@app.post("/tool_calls" , response_model=ToolCallResponse,
          dependencies=[Depends(verify_api_key)])
def call_tool(req: ToolCallRequest):
    fn = TOOLS.get(req.tool_name)
    if fn is None:
        raise HTTPException(status_code=404, detail="Tool not found")
    try:
        result = fn(**req.inputs)
        return ToolCallResponse(tool_name=req.tool_name, result=result)
    except TypeError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
