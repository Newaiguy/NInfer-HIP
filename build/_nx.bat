@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set ART=E:\infer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set CMD=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_true128kL.txt --ctx 131072 --kv rk4v4-e8 --max-new 12
echo ===A_126k_skipATTN===
set "NINFER_SKIP_ATTN_SIMT=1"
%CMD%
echo ===B_126k_skipMLP===
set "NINFER_SKIP_MLP=1"
%CMD%
echo ===C_126k_skipBOTH===
set "NINFER_SKIP_ATTN_SIMT=1"
%CMD%
echo ALLDONE_NX