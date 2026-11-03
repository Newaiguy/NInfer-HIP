@echo off
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===old6_base===
python probe_rebuilt\run_capture.py build\old6.exe %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 48 --kv rk4v4-e8
set NINFER_SKIP_MLP=1
echo ===old6_skipmlp===
python probe_rebuilt\run_capture.py build\old6.exe %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 48 --kv rk4v4-e8
set NINFER_SKIP_MLP=
echo ===h10_base===
python probe_rebuilt\run_capture.py build\H10.exe %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 48 --kv rk4v4-e8
set NINFER_SKIP_MLP=1
echo ===h10_skipmlp===
python probe_rebuilt\run_capture.py build\H10.exe %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 48 --kv rk4v4-e8
set NINFER_SKIP_MLP=
echo CMP_DONE
