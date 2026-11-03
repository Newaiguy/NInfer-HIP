@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_TRACE=1
for %%D in (1 2 3 4) do (
  echo === dw%%D ===
  python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens %%D > build\_dw%%D.txt 2>&1
)
echo DONE
