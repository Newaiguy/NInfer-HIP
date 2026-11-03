@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
python probe_rebuilt\compile_one.py "models/qwen3_5/execution/text.cpp"
python probe_rebuilt\swap_lib.py "models/qwen3_5/execution/text.cpp"
powershell -Command "Get-Process ninfer_mini_nordc -ErrorAction SilentlyContinue | Stop-Process -Force"
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo BUILD_DONE
