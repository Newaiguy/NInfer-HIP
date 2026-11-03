@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
D:\anaconda3\python.exe build\_mk10.py
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo LINK_RC=%ERRORLEVEL%
if not exist build\infer_mini_nordc.exe (copy /y build\old6.exe build\infer_mini_nordc.exe > nul & echo NO_EXE & goto :eof)
copy /y build\infer_mini_nordc.exe build\H10.exe > nul
echo ===H10 8K===
python probe_rebuilt\run_capture.py build\H10.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===H10 96K===
python probe_rebuilt\run_capture.py build\H10.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo ===H10 MTP===
python probe_rebuilt\run_capture.py build\H10.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2
echo DONE_H10