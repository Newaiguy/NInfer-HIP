@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_DEBUG_LAYERS=1
set NINFER_DUMP_MIN_T=1024
set NINFER_DUMP_MAX=1000
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 4 --kv bf16 > build\_D12k_bf16.txt 2>&1
echo d-bf16 done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 4 --kv int8 > build\_D12k_i8.txt 2>&1
echo d-i8 done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 4 --kv rk4v4-e8 > build\_D12k_i4.txt 2>&1
echo d-i4 done
echo ALLDONE