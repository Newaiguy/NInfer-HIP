@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===R1_126k_AR===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_true128kL.txt
echo ===R2_126k_AR===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_true128kL.txt
echo ===R3_126k_AR===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_true128kL.txt
echo ===R4_126k_AR_dbgp===
set "NINFER_SIMT_DBGP=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 4 --tasks tasks_true128kL.txt
echo ALLDONE_R126