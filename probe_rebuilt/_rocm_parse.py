import sys, io, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

html = open(r'D:\ninfer-hip-migrate\probe_rebuilt\_rocm101_releasenotes.html', encoding='utf-8', errors='replace').read()
# strip scripts/styles/tags
text = re.sub(r'<script.*?</script>', ' ', html, flags=re.S)
text = re.sub(r'<style.*?</style>', ' ', text, flags=re.S)
text = re.sub(r'<[^>]+>', ' ', text)
text = re.sub(r'&amp;', '&', text)
text = re.sub(r'&#8217;', "'", text)
text = re.sub(r'&#8212;', '--', text)
text = re.sub(r'[ \t]+', ' ', text)
lines = [l.strip() for l in text.splitlines()]
lines = [l for l in lines if l]
body = '\n'.join(lines)
print('text size:', len(body))

keywords = ['windows', 'gfx1201', 'rdna', '9070', 'wmma', 'hip', 'inference', 'performance', 'matrix']
pat = '|'.join(keywords)
count = 0
for m in re.finditer(r'[^\n]*(?:' + pat + r')[^\n]*', body, re.I):
    s = m.group(0).strip()
    if len(s) < 400:
        print('>>>', s)
        count += 1
        if count > 50:
            break
print('total printed:', count)
