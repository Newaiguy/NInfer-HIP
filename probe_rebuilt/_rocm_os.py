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

# Find the OS support section - look for a table-like content with OS names
for ph in ['Windows', 'Ubuntu', 'SUSE', 'RHEL', 'Supported operating systems', 'Operating system support', 'WSL2']:
    hits = [m.start() for m in re.finditer(re.escape(ph), body)]
    print(f'## {ph}: {len(hits)} hits')
    if hits:
        for idx in hits[-3:]:
            seg = body[max(0, idx-100): idx+500]
            print('   >>>', seg.replace('\n', ' ')[:550])
    print()