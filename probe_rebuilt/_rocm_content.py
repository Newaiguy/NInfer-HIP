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

# Search for unique factual phrases that appear only in real content (not TOC)
phrases = [
    'Windows 11',
    'Windows 10',
    'Windows Server',
    'LLVM',
    'hipcc',
    'clang',
    'WMMA',
    'gfx12',
    'wave32',
    'scheduler',
    'vectorization',
    'code object',
    'RDNA4',
    'RDNA 4',
    'AI PC',
    'NPU',
]
for ph in phrases:
    hits = [m.start() for m in re.finditer(re.escape(ph), body)]
    print(f'## {ph}: {len(hits)} hits')
    if hits:
        # print the LAST hit's context (usually real content after TOC)
        idx = hits[-1]
        seg = body[max(0, idx-120): idx+400]
        print('   ', seg.replace('\n', ' ')[:500])
        print()