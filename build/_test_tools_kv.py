#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verify native tool_calls on the KV-memory server (serve_mini).

Starts the server itself, then checks: non-stream tool call, streaming tool call,
tool-result round trip, and a plain text answer with tools advertised but unused.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

EXE = os.environ.get("SERVE_EXE", r"D:\ninfer-hip-migrate\build\infer_serve_r6.exe")
ARTIFACT = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8105
CTX = sys.argv[2] if len(sys.argv) > 2 else "65536"
BASE = f"http://127.0.0.1:{PORT}"
LOG = open(r"D:\ninfer-hip-migrate\build\_test_tools_kv_server.log", "w", encoding="utf-8", errors="replace")

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_building_count",
        "description": "Return how many buildings exist in the Xi Street dataset.",
        "parameters": {
            "type": "object",
            "properties": {"park": {"type": "string", "description": "Park name"}},
            "required": ["park"],
        },
    },
}]

QUESTION = [{"role": "user", "content": "用工具查一下熙街有几栋楼。"}]


def post(path, body, stream=False, timeout=900):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"})
    if not stream:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    chunks = []
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunks.append(json.loads(payload))
    return chunks


def wait_ready(timeout=600):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(BASE + "/v1/models", timeout=5) as response:
                response.read()
                return True
        except Exception:
            if process.poll() is not None:
                return False
            time.sleep(1.0)
    return False


def start():
    args = [EXE, ARTIFACT, "--host", "127.0.0.1", "--port", str(PORT),
            "--ctx", CTX, "--kv", "rk4v4-e8", "--spec", "mtp", "--draft-tokens", "5",
            "--effort", "medium", "--no-think", "--resident-tokens", "16384", "--archive-mib", "2048"]
    if CTX.isdigit() and int(CTX) > 65536:
        args += ["--resident-tokens", "32768", "--sink-tokens", "2048", "--archive-mib", "4096"]
    print("starting:", " ".join(args))
    return subprocess.Popen(args, stdout=LOG, stderr=subprocess.STDOUT, cwd=r"D:\ninfer-hip-migrate")


results = {}
try:
    process = start()
    if not wait_ready():
        print("FAIL: server never became ready")
        sys.exit(1)

    body = {"model": "ninfer-qwen3", "messages": QUESTION, "tools": TOOLS,
            "tool_choice": "auto", "max_tokens": 512, "temperature": 0, "stream": False}
    answer = post("/v1/chat/completions", body)
    choice = answer["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    ok = (choice["finish_reason"] == "tool_calls" and calls
          and calls[0]["function"]["name"] == "get_building_count")
    results["non_stream_tool_call"] = bool(ok)
    print("non_stream:", choice["finish_reason"], json.dumps(calls, ensure_ascii=False)[:200])

    stream_body = dict(body, stream=True)
    chunks = post("/v1/chat/completions", stream_body, stream=True)
    deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
    tail = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices")]
    streamed = [d for d in deltas if d.get("tool_calls")]
    ok = tail and tail[-1] == "tool_calls" and streamed
    results["stream_tool_call"] = bool(ok)
    print("stream: chunks=%d finish=%s tool_deltas=%s"
          % (len(chunks), tail[-1] if tail else None,
             json.dumps(streamed, ensure_ascii=False)[:200] if streamed else None))

    arguments = calls[0]["function"]["arguments"] if calls else "{}"
    roundtrip = {
        "model": "ninfer-qwen3",
        "messages": QUESTION + [
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": calls[0]["id"] if calls else "call_0",
             "content": json.dumps({"buildings": 46, "shops": 12})},
        ],
        "tools": TOOLS, "max_tokens": 512, "temperature": 0, "stream": False,
    }
    answer = post("/v1/chat/completions", roundtrip)
    choice = answer["choices"][0]
    text = choice["message"].get("content") or ""
    results["roundtrip_answer"] = "46" in text
    print("roundtrip:", choice["finish_reason"], repr(text[:160]))

    plain = {"model": "ninfer-qwen3", "messages": [{"role": "user", "content": "用一句话介绍你自己。"}], "tools": TOOLS,
             "max_tokens": 384, "temperature": 0, "stream": False}
    answer = post("/v1/chat/completions", plain)
    choice = answer["choices"][0]
    content = choice["message"].get("content") or ""
    results["plain_text_still_works"] = bool(content.strip())
    print("plain:", choice["finish_reason"], repr(content[:120]))
finally:
    if "process" in dir() and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=30)
        except Exception:
            process.kill()
    LOG.close()

print(json.dumps(results, ensure_ascii=False))
print("RESULT", "PASS" if all(results.values()) else "FAIL")
with open(r"D:\ninfer-hip-migrate\build\_test_tools_kv_results.json", "w", encoding="utf-8") as handle:
    json.dump(results, handle, ensure_ascii=False, indent=2)
