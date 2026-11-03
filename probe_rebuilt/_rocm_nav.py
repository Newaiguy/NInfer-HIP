import subprocess, sys, io, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def get(url):
    r = subprocess.run(['cmd', '/c', 'curl -s -x http://127.0.0.1:7897 --max-time 25 "' + url + '"'],
                       capture_output=True, text=True, errors='replace')
    return r.stdout

# fetch the 10.1.0 root and extract all internal links
html = get('https://rocm.docs.amd.com/en/docs-10.1.0/')
print('root size:', len(html))
links = set()
for m in re.finditer(r'href="(/en/docs-10\.1\.0[^"]*)"', html):
    links.add(m.group(1))
for m in re.finditer(r'href="([^"#][^"]*)"', html):
    h = m.group(1)
    if any(k in h.lower() for k in ['release', 'whats', 'news', 'install', 'win']):
        links.add(h)
print('total candidate links:', len(links))
for l in sorted(links):
    print(l)