@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===MEM budget=== > build\_mem.txt
for %%C in (49152 98304 131072) do (
  echo --- ctx=%%C --- >> build\_mem.txt
  %RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx %%C --max-new 4 --kv rk4v4-e8 >> build\_mem.txt 2>&1
)
echo DONE_MEM
