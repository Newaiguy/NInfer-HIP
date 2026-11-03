@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
for %%R in (1 2 3) do (
  taskkill /f /im ninfer_mini_nordc.exe 2>nul
  timeout /t 2 >nul 2>&1
  python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv rk4v4-e8 --no-graph > build\_R%%R.txt 2>&1
)
echo RUNS_DONE
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 32768 --max-new 32 --kv rk4v4-e8 > build\_R32k.txt 2>&1
echo ALLDONE