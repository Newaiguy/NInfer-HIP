import re, json, urllib.request

req = urllib.request.Request(
    "https://www.bilibili.com/video/BV15VaD6EEQQ",
    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
)
html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="replace")

m = re.search(r"__INITIAL_STATE__\s*=\s*(\{.*?\})\s*</script>", html, re.S)
if not m:
    m = re.search(r"__INITIAL_STATE__\s*=\s*(\{.*?\})\s*;?\s*\(function", html, re.S)

if m:
    try:
        st = json.loads(m.group(1))
    except Exception as e:
        print("INITIAL_STATE parse err:", e)
        st = None
    if st:
        vd = st.get("videoData", {})
        print("title:", vd.get("title"))
        print("desc:", (vd.get("desc") or "")[:800])
        print("pubdate:", vd.get("pubdate"))
        print("duration:", vd.get("duration"), "s")
        print("view:", vd.get("stat", {}).get("view"))
        print("tname:", vd.get("tname"))
        tags = st.get("tags", [])
        print("tags:", [t.get("tag_name") for t in tags][:10])
        rel = st.get("related", [])
        print("related:", [(r.get("title") or "")[:40] for r in rel][:6])
else:
    print("no INITIAL_STATE found")
    for pat in [r'"title":"([^"]+)"', r"<h1[^>]*>([^<]+)</h1>"]:
        mm = re.search(pat, html)
        if mm:
            print("fallback title:", mm.group(1))
            break