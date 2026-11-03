import sys, io, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

html = open(r'D:\ninfer-hip-migrate\probe_rebuilt\_rocm101_home.html', encoding='utf-8', errors='replace').read()
print('html size:', len(html))

# All internal hrefs
links = set()
for m in re.finditer(r'href="([^"]+)"', html):
    links.add(m.group(1))
print('total hrefs:', len(links))

# print any that look like navigation/release pages
for l in sorted(links):
    ll = l.lower()
    if any(k in ll for k in ['release', 'what', 'new', 'news', 'install', 'win', 'system', 'intro', 'index']):
        print('NAV:', l)
