import http.client, json
c = http.client.HTTPConnection("127.0.0.1", 18200, timeout=15)
for path in ("/health", "/v1/models"):
    try:
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()[:200]
        print(path, r.status, body[:160])
    except Exception as e:
        print(path, "ERR", repr(e))
    c = http.client.HTTPConnection("127.0.0.1", 18200, timeout=15)
