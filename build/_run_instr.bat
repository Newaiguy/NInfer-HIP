@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo === 22k instr int4 ===
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22k_instr.txt --ctx 40960 --max-new 40 --kv rk4v4-e8 > build\_I22_int4.txt 2>&1
echo === 22k instr bf16 ===
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22k_instr.txt --ctx 40960 --max-new 40 --kv bf16 > build\_I22_bf16.txt 2>&1
echo === 31k instr int4 ===
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_31k_instr.txt --ctx 40960 --max-new 40 --kv rk4v4-e8 > build\_I31_int4.txt 2>&1
echo ALLDONE
