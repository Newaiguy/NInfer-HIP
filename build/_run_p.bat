@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22k_instr.txt --ctx 40960 --max-new 40 --kv rk4v4-e8 > build\_P22k_int4.txt 2>&1
echo 22k done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_24k_instr.txt --ctx 40960 --max-new 40 --kv rk4v4-e8 > build\_P24k_int4.txt 2>&1
echo 24k done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_long.txt --ctx 40960 --max-new 40 --kv rk4v4-e8 > build\_P32k_int4.txt 2>&1
echo 32k done
echo ALLDONE
