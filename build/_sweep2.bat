@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===SWEEP2 ctx vs decode (48K prompt)=== > build\_sweep2.txt
for %%C in (65536 81920 98304 114688) do (
  echo --- ctx=%%C --- >> build\_sweep2.txt
  %RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx %%C --max-new 12 --kv rk4v4-e8 >> build\_sweep2.txt 2>&1
)
echo DONE_SWEEP2
