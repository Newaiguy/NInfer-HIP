@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 24 --kv bf16 > build\_S14k_bf16.txt 2>&1
echo leg done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 24 --kv rk4v4-e8 > build\_S14k_i4.txt 2>&1
echo leg done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 24 --kv int8 --no-graph > build\_S14k_i8_ng.txt 2>&1
echo leg done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_13000tok.txt --ctx 40960 --max-new 24 --kv int8 > build\_S13k_i8.txt 2>&1
echo leg done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_13500tok.txt --ctx 40960 --max-new 24 --kv int8 > build\_S13k5_i8.txt 2>&1
echo leg done
echo ALLDONE