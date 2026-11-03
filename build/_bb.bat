@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_ben300.txt --ctx 8192 --max-new 16 --kv bf16 > build\_B300.txt 2>&1
echo B300_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_ben2000.txt --ctx 8192 --max-new 16 --kv bf16 > build\_B2000.txt 2>&1
echo B2000_DONE
echo ALLDONE