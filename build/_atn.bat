@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF -DNINFER_HW_WMMMA -DNINFER_K_TILE -DNINFER_ACCEPT_FORCE_SINGLE
python probe_rebuilt\compile_one.py ops\softmax_attention\dense\causal_cache\causal_softmax_attention.cpp
python probe_rebuilt\swap_lib.py ops\softmax_attention\dense\causal_cache\causal_softmax_attention.cpp
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
set PYTHONIOENCODING=utf-8
echo ===ATN 96K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo DONE_ATN