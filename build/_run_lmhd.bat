@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_TRACE=1
for %%D in (1 2 3) do (
  echo === ascii lmhd dw%%D ===
  python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii.txt --ctx 16384 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens %%D --lm-head-draft > build\_lh_dw%%D.txt 2>&1
)
echo DONE
