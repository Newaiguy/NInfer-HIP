@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo === 22165 bf16 ===
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22000tok.txt --ctx 40960 --max-new 8 --kv bf16 > build\_C22k_bf16.txt 2>&1
echo === 21226 bf16 ===
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_21000tok.txt --ctx 40960 --max-new 8 --kv bf16 > build\_C21k_bf16.txt 2>&1
echo === 22165 int4 rep2 ===
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_C22k_int4b.txt 2>&1
echo ALLDONE
