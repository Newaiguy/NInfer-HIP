@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===A_126k_splits256===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_true128kL.txt --ctx 131072 --max-new 12 --kv rk4v4-e8
echo ===B_48k_splits256===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_cp64kL.txt --ctx 65536 --max-new 12 --kv rk4v4-e8
echo ===C_529_correctness===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv rk4v4-e8
echo ===D_126k_needle===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8
echo ALLDONE_SP256