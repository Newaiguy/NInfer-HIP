@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
D:\anaconda3\python.exe build\_mkold.py h9
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo LINK_RC=%ERRORLEVEL%
if not exist build\infer_mini_nordc.exe echo NO_EXE & goto :eof
copy /y build\infer_mini_nordc.exe build\H9.exe > nul
echo ===H9 8K===
python probe_rebuilt\run_capture.py build\H9.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===H9 96K===
python probe_rebuilt\run_capture.py build\H9.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo DONE_H9