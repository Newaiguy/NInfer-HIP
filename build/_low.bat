@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set "RUN=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 81920 --max-new 12 --kv rk4v4-e8"
echo ===A_base===
%RUN%
echo ===B_nozeroinit===
set "NINFER_KV_ZERO_INIT=0"
%RUN%
set "NINFER_KV_ZERO_INIT="
echo ===C_chunk256===
set "NINFER_PREFILL_CHUNK=256"
%RUN%
set "NINFER_PREFILL_CHUNK="
echo ALLDONE_LOW