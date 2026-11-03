@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
taskkill /f /im infer_mini_nordc.exe >nul 2>&1
python probe_rebuilt\compile_one.py "models/qwen3_5/program/decode.cpp"
python probe_rebuilt\compile_one.py "models/qwen3_5/execution/text.cpp"
python probe_rebuilt\compile_one.py "ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp"
python probe_rebuilt\swap_lib.py "models/qwen3_5/program/decode.cpp"
python probe_rebuilt\swap_lib.py "models/qwen3_5/execution/text.cpp"
python probe_rebuilt\swap_lib.py "ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp"
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo QUIET_BUILD_DONE
