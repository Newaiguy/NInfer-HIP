@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===GS_before===
cmd /c "build\gpustate.exe"
echo ===A_48k_AR===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 96 --tasks tasks_cp64kL.txt
echo ===B_48k_MTP_dw2===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 96 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
echo ===GS_after===
cmd /c "build\gpustate.exe"
echo ALLDONE_ST2