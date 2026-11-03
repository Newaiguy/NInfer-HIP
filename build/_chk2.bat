@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===CHUNK vs decode at ctx131072 (48K prompt)=== > build\_chk2.txt
for %%P in (512 256) do (
  echo --- chunk=%%P --- >> build\_chk2.txt
  set NINFER_PREFILL_CHUNK=%%P
  %RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> build\_chk2.txt 2>&1
)
set NINFER_PREFILL_CHUNK=
echo --- chunk=default(1024) repeat --- >> build\_chk2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> build\_chk2.txt 2>&1
echo DONE_CHK2
