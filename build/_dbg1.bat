@echo off
cd /d D:\ninfer-hip-migrate
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set PYTHONIOENCODING=utf-8
set NINFER_DEBUG_LAYERS=1
set NINFER_DUMP_MIN_T=1
set NINFER_DUMP_MAX=6000
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
for %%R in (1 2 3) do (
  echo === RUN %%R ===
  python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv rk4v4-e8 --no-graph > build\_D%%R.txt 2>&1
  echo RUN %%R done
)
echo ALLDONE
