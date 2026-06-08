import os
from fastapi import FastAPI, Depends, Security, Request
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader
from fastapi import HTTPException
from mcp_server.tools import TOOLS, get_tool_schema

app = FastAPI(title="MCP Server")

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
PROTOCOL_VERSION = "2024-11-05"


def verify_api_key(key: str = Security(API_KEY_HEADER)):
    expected = os.environ.get("MCP_API_KEY")
    if expected and key != expected:
        raise HTTPException(status_code=403, detail="Forbidden")


def ok(rpc_id, result) -> dict:
    return {"jsonrpc": "2.0", "id": rpc_id, "result": result}


def err(rpc_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}}


@app.post("/mcp", dependencies=[Depends(verify_api_key)])
async def mcp_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(err(None, -32700, "Parse error"))

    # JSON-RPC notifications omit `id` and must not receive a response
    is_notification = "id" not in body
    rpc_id = body.get("id")
    method = body.get("method", "")
    params = body.get("params") or {}

    if is_notification:
        return Response(status_code=202)

    if method == "initialize":
        return JSONResponse(ok(rpc_id, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "MCP Server", "version": "1.0.0"},
        }))

    if method == "ping":
        return JSONResponse(ok(rpc_id, {}))

    if method == "tools/list":
        tools = [
            {
                "name": name,
                "description": fn.__doc__ or "",
                "inputSchema": get_tool_schema(fn),
            }
            for name, fn in TOOLS.items()
        ]
        return JSONResponse(ok(rpc_id, {"tools": tools}))

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments", {})
        fn = TOOLS.get(name)
        if fn is None:
            return JSONResponse(err(rpc_id, -32601, f"Tool not found: {name}"))
        try:
            result = fn(**arguments)
            return JSONResponse(ok(rpc_id, {
                "content": [{"type": "text", "text": str(result)}],
                "isError": False,
            }))
        except TypeError as e:
            return JSONResponse(ok(rpc_id, {
                "content": [{"type": "text", "text": str(e)}],
                "isError": True,
            }))

    return JSONResponse(err(rpc_id, -32601, f"Method not found: {method}"))


@app.get("/health")
def health():
    return {"status": "ok"}