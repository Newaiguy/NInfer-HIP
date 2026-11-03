@echo off
setlocal
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set PYTHONIOENCODING=utf-8
echo ===AR_H_t3kL_ctx8192===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks\tasks_t3kL.txt --ctx 8192 --max-new 100 --kv rk4v4-e8
echo ===AR_I_cp32kL_ctx49152===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks\tasks_cp32kL.txt --ctx 49152 --max-new 100 --kv rk4v4-e8
echo ALLDONE_AR