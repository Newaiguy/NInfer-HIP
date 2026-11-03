@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_SIMT_SPLITS=32
for %%i in (1 2 3 4 5) do (
  python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_r24_%%i.txt 2>&1
  echo run %%i done
)
echo ALLDONE
