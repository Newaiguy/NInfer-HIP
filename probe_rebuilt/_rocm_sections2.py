import sys, io, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

html = open(r'D:\ninfer-hip-migrate\probe_rebuilt\_rocm101_releasenotes.html', encoding='utf-8', errors='replace').read()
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

# Grab the two dense, relevant sections: HIP feature highlights body +
# "Operating system support" (Win11) + hardware support + AI inference/frameworks
targets = [
    'Operating system support update',
    'AI inference and frameworks',
    'HIP feature highlights',
    'Expanded AMD GPU support',
    'Runtime and compilers',
]
for t in targets:
    idx = body.find(t)
    if idx == -1:
        print('NOT FOUND:', t)
        continue
    print('=' * 50, t)
    # print 1200 chars after heading
    seg = body[idx: idx + 1200]
    print(seg)
    print()