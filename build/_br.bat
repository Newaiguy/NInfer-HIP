@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set "RUN=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 20 --spec mtp --draft-tokens 2"
echo ===A_64k_real_ctx65536_mtp2===
%RUN% --tasks tasks_cp64km.txt --ctx 65536
echo ===B_96k_real_ctx98304_mtp2===
%RUN% --tasks tasks_fw96k.txt --ctx 98304
echo ===C_96k_real_ctx98304_AR===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 20 --tasks tasks_fw96k.txt --ctx 98304
echo ALLDONE_BR