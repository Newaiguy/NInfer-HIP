# -*- coding: utf-8 -*-
import subprocess, os
src = u'S:\\NLP\u81ea\u7136\u8bed\u8a00'
dst = r'D:\ninfer-hip-migrate\build\q38'
r = subprocess.run(['cmd', '/c', 'mklink', '/J', dst, src],
                   capture_output=True, text=True, errors='replace')
print('rc:', r.returncode)
print('out:', r.stdout)
print('err:', r.stderr)
p = dst + r'\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf'
print('target accessible:', os.path.exists(p))