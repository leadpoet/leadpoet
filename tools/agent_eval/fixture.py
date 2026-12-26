#!/usr/bin/env python3
"""Small read-only MCP stdio fixture for deterministic agent evaluation."""

import json
import os
import sys
from pathlib import Path

from play import response as tool_result

PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "sn71-agent-eval-fixture"
SERVER_VERSION = "1.0.0"


def load_fixture(path):
    with open(path, "r", encoding="utf-8") as source:
        fixture = json.load(source)
    if not isinstance(fixture, dict):
        raise ValueError("fixture must be a JSON object")
    raw_tools = fixture.get("tools")
    if not isinstance(raw_tools, dict):
        raise ValueError("fixture.tools must be an object")
    tools = {}
    for name, responses in raw_tools.items():
        if not isinstance(name, str) or not name:
            raise ValueError("tool names must be non-empty strings")
        if not isinstance(responses, list) or not responses or not all(
            isinstance(response, str) for response in responses
        ):
            raise ValueError("each tool must map to a non-empty list of strings")
        tools[name] = responses
    raw_hints = fixture.get("hints", {})
    if not isinstance(raw_hints, dict) or not all(
        isinstance(name, str) and isinstance(hint, str)
        for name, hint in raw_hints.items()
    ):
        raise ValueError("fixture.hints must map tool names to description strings")
    return fixture, raw_hints


def rpc_error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def append_call(path, name, result_text):
    with path.open("a", encoding="utf-8") as call_log:
        call_log.write(json.dumps({"name": name, "result": result_text}, ensure_ascii=False) + "\n")
        call_log.flush()
        os.fsync(call_log.fileno())


def main():
    if len(sys.argv) != 3:
        raise ValueError("usage: fixture.py <fixture.json> <calls.jsonl>")
    fixture, hints = load_fixture(sys.argv[1])
    tools = fixture["tools"]
    call_log_path = Path(sys.argv[2])
    if not call_log_path.parent.is_dir():
        raise ValueError("calls log parent directory must already exist")

    calls_seen = []
    for raw_line in sys.stdin.buffer:
        try:
            request = json.loads(raw_line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            sys.stdout.write(json.dumps(rpc_error(None, -32700, "Parse error"), separators=(",", ":")) + "\n")
            sys.stdout.flush()
            continue
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            request_id = request.get("id") if isinstance(request, dict) else None
            if isinstance(request, dict) and "id" not in request:
                continue
            response = rpc_error(request_id, -32600, "Invalid Request")
        else:
            request_id = request.get("id")
            method = request.get("method")
            params = request.get("params", {})
            if not isinstance(method, str):
                response = rpc_error(request_id, -32600, "Invalid Request")
            elif "id" not in request:
                # MCP notifications do not receive a JSON-RPC response.
                continue
            elif method == "initialize":
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    },
                }
            elif method == "ping":
                response = {"jsonrpc": "2.0", "id": request_id, "result": {}}
            elif method == "tools/list":
                listed = [
                    {
                        "name": name,
                        "description": hints.get(name, f"Deterministic fixture tool {name}."),
                        "inputSchema": {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                        "annotations": {
                            "readOnlyHint": True,
                            "destructiveHint": False,
                            "idempotentHint": False,
                            "openWorldHint": False,
                        },
                    }
                    for name in tools
                ]
                response = {"jsonrpc": "2.0", "id": request_id, "result": {"tools": listed}}
            elif method == "tools/call":
                if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                    response = rpc_error(request_id, -32602, "tools/call requires a tool name")
                elif params.get("arguments", {}) not in ({}, None):
                    response = rpc_error(request_id, -32602, "fixture tools accept no arguments")
                else:
                    name = params["name"]
                    if name in tools:
                        result_text = tool_result(fixture, calls_seen, name)
                        calls_seen.append(name)
                        is_error = False
                    else:
                        result_text = f"Unknown tool: {name}"
                        is_error = True
                    append_call(call_log_path, name, result_text)
                    response = {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": result_text}],
                            "isError": is_error,
                        },
                    }
            else:
                response = rpc_error(request_id, -32601, "Method not found")

        sys.stdout.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"fixture server: {exc}", file=sys.stderr)
        raise SystemExit(2)
