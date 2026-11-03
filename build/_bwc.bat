@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_ALLOC_BW=1
echo ===B65536===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_t3k.txt --ctx 65536
echo ===B69632===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_t3k.txt --ctx 69632
echo ===B81920===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_t3k.txt --ctx 81920
echo ALLDONE_BW