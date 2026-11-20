import json, urllib.request
BASE = "http://127.0.0.1:8107"
tools = [{"type": "function", "function": {"name": "get_building_count", "description": "Return how many buildings exist in the Xi Street dataset.", "parameters": {"type": "object", "properties": {"park": {"type": "string"}}, "required": ["park"]}}}]
body = {"model": "ninfer-qwen3", "messages": [{"role": "user", "content": "用工具查一下熙街有几栋楼。"}], "tools": tools, "max_tokens": 300, "temperature": 0}
req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=900) as r:
    print(r.read().decode()[:600])
