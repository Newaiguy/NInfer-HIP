@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_ben300.txt --ctx 4096 --max-new 300 --kv bf16 --think > build\_T1.txt 2>&1
echo T1_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_sw_4k.txt --ctx 8192 --max-new 300 --kv bf16 --think > build\_T2.txt 2>&1
echo T2_DONE
echo ALLDONE