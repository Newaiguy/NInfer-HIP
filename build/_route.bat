@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_ATTN_TRACE=1
set NINFER_MTDBG=1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
for %%d in (1 2 3) do (
  echo ===dw%%d===
  python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 6 --kv rk4v4-e8 --spec mtp --draft-tokens %%d
)
echo ALLDONE_ROUTE
