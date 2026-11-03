@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_DEBUG_LAYERS=1
set NINFER_DUMP_MIN_T=24
set NINFER_DUMP_MAX_ELEMS=200000
set NINFER_DUMP_MAX=1200
for %%R in (A B C) do (
  taskkill /f /im infer_mini_nordc.exe 2>nul
  timeout /t 2 >nul 2>&1
  set NINFER_DUMP_LAYERS=D:/ninfer-hip-migrate/build/_L%%R
  python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv rk4v4-e8 --no-graph > build\_L%%R.txt 2>&1
)
echo ALLDONE