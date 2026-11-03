# P0-2 bisect chain: after bs95k finishes, launch the next midpoint test.
# If 95k => NaN  : next = ids_94720 (bisect (92160, 95232])
# If 95k => OK   : next = ids_96256 (bisect (95232, 97280])
import os, re, sys, time, subprocess

os.chdir(r'D:\ninfer-hip-migrate')
EXE = r'D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe'
MODEL = r'E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer'
ERR, OUT = r'D:\ninfer-hip-migrate\build_nordc\bs95k.err', r'D:\ninfer-hip-migrate\build_nordc\bs95k.out'

# 1) wait for bs95k to finish
deadline = time.time() + 600
while time.time() < deadline:
    try:
        out = open(OUT, encoding='utf-8', errors='replace').read()
    except Exception:
        out = ''
    if 'prompt=' in open(ERR, encoding='utf-8', errors='replace').read():
        break
    time.sleep(10)
else:
    print('TIMEOUT waiting bs95k'); sys.exit(1)

err = open(ERR, encoding='utf-8', errors='replace').read()
out = open(OUT, encoding='utf-8', errors='replace').read()
print('--- bs95k err tail ---'); print('\n'.join(err.splitlines()[-3:]))
print('--- bs95k out tail ---'); print('\n'.join(out.splitlines()[-6:]))

nan = re.search(r'\bnan\b', out, re.IGNORECASE) is not None or 'NaN' in out
print('bs95k NaN?', nan)

# 2) pick next
if nan:
    next_ct, next_ids = 94720, r'D:\ninfer-hip-migrate\ids_94720.txt'
    tag = 'bs94720'
else:
    next_ct, next_ids = 96256, r'D:\ninfer-hip-migrate\ids_96256.txt'
    tag = 'bs96256'

# make the ids file (prefix of ids_100000)
ids100 = [int(x) for x in open(r'D:\ninfer-hip-migrate\ids_100000.txt').read().split()]
with open(next_ids, 'w') as f:
    f.write('\n'.join(str(x) for x in ids100[:next_ct]))
print(f'wrote {next_ids} with {next_ct} tokens')

cmd = [EXE, MODEL, 'x', '--ctx', '100000', '--ids', next_ids, '--max-new', '40',
       '--kv', 'int8', '--no-graph']
print('launching', tag, next_ct)
with open(rf'D:\ninfer-hip-migrate\build_nordc\{tag}.err', 'w') as fe, \
     open(rf'D:\ninfer-hip-migrate\build_nordc\{tag}.out', 'w') as fo:
    subprocess.run(cmd, stdout=fo, stderr=fe, timeout=3600)
print('done', tag)