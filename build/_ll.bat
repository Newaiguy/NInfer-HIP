@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_ben300.txt --ctx 4096 --max-new 300 --kv bf16 > build\_L1.txt 2>&1
echo L1_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_d0.txt --ctx 4096 --max-new 300 --kv bf16 > build\_L2.txt 2>&1
echo L2_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_sw_4k.txt --ctx 8192 --max-new 300 --kv bf16 > build\_L3.txt 2>&1
echo L3_DONE
echo ALLDONE