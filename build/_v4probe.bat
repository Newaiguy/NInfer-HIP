@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_EXTRA_DEFS=-DNINFER_V4_NOALU
call build\_rebuild_g.bat ops\softmax_attention\dense\causal_cache\prompt.cu
echo V4PROBE_BUILD_DONE