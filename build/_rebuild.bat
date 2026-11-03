@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe > nul 2>&1
python probe_rebuilt\compile_one.py ops/softmax_attention/dense/causal_cache/decode_t1_wmma_launch.cu
python probe_rebuilt\swap_lib.py ops/softmax_attention/dense/causal_cache/decode_t1_wmma_launch.cu
python -c "d=open(r'build_nordc/ninfer_hip.lib','rb').read(); print('LIB smax', d.count(b'simt-smax'), 'upd', d.count(b'simt-upd'))"
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
python -c "d=open(r'build/ninfer_mini_nordc.exe','rb').read(); print('EXE smax', d.count(b'simt-smax'), 'upd', d.count(b'simt-upd'))"
echo ALLDONE
