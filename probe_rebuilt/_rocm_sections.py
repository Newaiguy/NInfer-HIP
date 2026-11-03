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

# Find sections: extract paragraph windows around the most relevant headings
targets = [
    'AI inference and frameworks',
    'HIP feature highlights',
    'HIP supports hipExtHostRegisterCoarseGrained on Windows',
    'HIP event tracing',
    'rocSPARSE optimizes Level 2/3 routines for RDNA4',
    'RDNA 4 ISA reference',
    'Compatibility matrix',
    'Windows',
    'gfx1201',
    '9070',
    'RX 9070',
    'RDNA4',
    'matrix core',
    'WMMA',
]
for t in targets:
    print('=' * 40, t)
    for m in re.finditer(re.escape(t), body, re.I):
        start = max(0, m.start() - 200)
        end = min(len(body), m.end() + 500)
        seg = body[start:end].replace('\n', ' | ')
        print('---', seg[:700])
        break  # first occurrence per target
