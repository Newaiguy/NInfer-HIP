@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im infer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_DEBUG_LAYERS=1
set NINFER_DUMP_MIN_T=24
set NINFER_DUMP_MAX=420
set NINFER_DUMP_LAYERS=D:/ninfer-hip-migrate/build/_LA
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv rk4v4-e8 --no-graph > build\_LA.txt 2>&1
taskkill /f /im infer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set NINFER_DUMP_LAYERS=D:/ninfer-hip-migrate/build/_LB
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv rk4v4-e8 --no-graph > build\_LB.txt 2>&1
taskkill /f /im infer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set NINFER_DUMP_LAYERS=D:/ninfer-hip-migrate/build/_LC
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv rk4v4-e8 --no-graph > build\_LC.txt 2>&1
echo ALLDONE