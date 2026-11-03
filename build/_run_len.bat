@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_8000tok.txt --ctx 40960 --max-new 32 --kv int8 > build\_S8k_i8.txt 2>&1
echo leg-tasks_8000tok.txt done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_12000tok.txt --ctx 40960 --max-new 32 --kv int8 > build\_S12k_i8.txt 2>&1
echo leg-tasks_12000tok.txt done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 32 --kv int8 > build\_S14k_i8.txt 2>&1
echo leg-tasks_14000tok.txt done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_short.txt --ctx 40960 --max-new 32 --kv int8 > build\_S5k6_i8.txt 2>&1
echo leg-tasks_short.txt done
echo ALLDONE