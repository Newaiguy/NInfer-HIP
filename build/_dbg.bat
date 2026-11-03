@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set "NINFER_SIMT_DBGP=1"
echo ===A_126k_AR_dbgp===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_true128kL.txt
echo ===B_48k_MTP_dbgp===
set "NINFER_SIMT_DBGP="
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
echo ALLDONE_DBG