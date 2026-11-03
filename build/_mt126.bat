@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set "RUN=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 20 --tasks tasks_true128kL.txt --ctx 126464"
echo ===A_126k_mtp_dw2===
%RUN% --spec mtp --draft-tokens 2
echo ===B_126k_mtp_dw1===
%RUN% --spec mtp --draft-tokens 1
echo ===C_126k_AR_repeat===
%RUN%
echo ALLDONE_MT126