@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_DEBUG_LAYERS=1
set NINFER_DUMP_MIN_T=99
set NINFER_DUMP_MAX=2000
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 1 --kv bf16 > build\_T99_bf16.txt 2>&1
echo t99-bf16 done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 1 --kv int8 > build\_T99_i8.txt 2>&1
echo t99-i8 done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 1 --kv rk4v4-e8 > build\_T99_i4.txt 2>&1
echo t99-i4 done
echo ALLDONE