@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_sw_4k.txt --ctx 8192 --max-new 12 --kv rk4v4-e8 > build\_SW4.txt 2>&1
echo SW4_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_sw_8k.txt --ctx 12288 --max-new 12 --kv rk4v4-e8 > build\_SW8.txt 2>&1
echo SW8_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_sw_16k.txt --ctx 20480 --max-new 12 --kv rk4v4-e8 > build\_SW16.txt 2>&1
echo SW16_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_sw_24k.txt --ctx 28672 --max-new 12 --kv rk4v4-e8 > build\_SW24.txt 2>&1
echo SW24_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_sw_24k.txt --ctx 28672 --max-new 12 --kv bf16 > build\_SW24b.txt 2>&1
echo ALLDONE