@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe > nul 2>&1
python probe_rebuilt\compile_one.py ops/softmax_attention/dense/causal_cache/decode_t1_wmma_launch.cu
python probe_rebuilt\swap_lib.py ops/softmax_attention/dense/causal_cache/decode_t1_wmma_launch.cu
python probe_rebuilt\compile_one.py ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp
python probe_rebuilt\swap_lib.py ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp
python -c "d=open(r'build_nordc/ninfer_hip.lib','rb').read(); print('LIB decwmma', d.count(b'decwmma'), 'fallback', d.count(b'attn-fallback'))"
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
python -c "d=open(r'build/ninfer_mini_nordc.exe','rb').read(); print('EXE decwmma', d.count(b'decwmma'), 'fallback', d.count(b'attn-fallback'))"
echo ALLDONE