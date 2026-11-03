@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set CMD=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 96 --tasks tasks_true128kL.txt
echo ===A_126k_AR_maxnew96===
%CMD%
echo ===B_126k_MTP_dw2_maxnew96===
%CMD% --spec mtp --draft-tokens 2
echo ===C_48k_MTP_dw2_maxnew96===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 96 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
echo ALLDONE_MTP256