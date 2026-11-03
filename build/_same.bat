@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set "RUN=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 20"
echo ===A_ours_126k_ctx126464_AR===
%RUN% --tasks tasks_true128kL.txt --ctx 126464
echo ===B_ours_96k_ctx98304_AR===
%RUN% --tasks tasks_fw96k.txt --ctx 98304
echo ===C_ours_65k_ctx65536_AR===
%RUN% --tasks tasks_fw64k.txt --ctx 65536
echo ===D_ours_65k_ctx65536_MTP2===
%RUN% --tasks tasks_fw64k.txt --ctx 65536 --spec mtp --draft-tokens 2
echo ALLDONE_SAME