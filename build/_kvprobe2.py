import http.client, json
def probe(method, path, payload=None):
    c = http.client.HTTPConnection("127.0.0.1", 18200, timeout=20)
    hdr = {"Content-Type": "application/json"}
    body = json.dumps(payload).encode() if payload is not None else None
    try:
        c.request(method, path, body=body, headers=hdr)
        r = c.getresponse()
        data = r.read()[:160]
        print(method, path, "->", r.status, data[:140])
    except Exception as e:
        print(method, path, "ERR", repr(e))

probe("GET", "/props")
probe("POST", "/completion", {"prompt": "hi", "n_predict": 1})
probe("POST", "/v1/completions", {"prompt": "hi", "max_tokens": 1})
probe("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1})
