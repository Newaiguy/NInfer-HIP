@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===A_AR_nosleep===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt
echo ===SLEEP45===
ping -n 46 127.0.0.1 > nul
echo ===B_AR_after_sleep===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt
echo ===C_MTP_after_sleep===
ping -n 46 127.0.0.1 > nul
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
echo ===D_MTP_imm===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
echo ALLDONE_SLP