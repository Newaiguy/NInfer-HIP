@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
for %%k in (bf16 int8 rk4v4-e8) do (
  python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 32768 --max-new 2 --kv %%k --no-graph > build\_pf_%%k.txt 2>&1
  echo DONE %%k
)
echo ALLDONE
