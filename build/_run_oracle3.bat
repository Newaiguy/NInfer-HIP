@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_TRACE=1
set NINFER_MTP_DEBUG=1
for %%c in (1 2) do (
  set NINFER_MTP_COL_BACK=%%c
  python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 32768 --max-new 4 --kv bf16 --no-graph --spec mtp --draft-tokens 3 > build\_oracle2_%%c.txt 2>&1
)
echo ALLDONE
