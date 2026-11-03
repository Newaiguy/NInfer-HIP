import subprocess, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

paths = [
    'release/notes', 'release-notes', 'release/notes.html', 'release-notes.html',
    'whats-new', 'whats-new.html', 'about/release-notes', 'about/release-notes.html',
    'release/index.html', 'release/whats-new.html', 'release/whats_new.html',
    'install/windows-install.html', 'install/install-windows.html', 'windows.html',
]
for p in paths:
    url = 'https://rocm.docs.amd.com/en/docs-10.1.0/' + p
    r = subprocess.run(
        ['cmd', '/c', f'curl -s -x http://127.0.0.1:7897 --max-time 15 -o NUL -w "%{{http_code}}" "{url}"'],
        capture_output=True, text=True, errors='replace')
    code = r.stdout.strip() or r.stderr.strip() or 'ERR'
    print(f'{code:>5}  {p}')
