@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_tc.txt --ctx 512 --max-new 16 --kv bf16 > build\_TC.txt 2>&1
echo TC_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_needle.txt --ctx 16384 --max-new 16 --kv rk4v4-e8 > build\_NF.txt 2>&1
echo NF_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_sw_4k.txt --ctx 8192 --max-new 16 --kv bf16 > build\_SW4b.txt 2>&1
echo ALLDONE