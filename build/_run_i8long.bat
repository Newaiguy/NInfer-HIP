@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_long.txt --ctx 40960 --max-new 32 --kv int8 > build\_I31k_int8.txt 2>&1
echo l31k done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_64k.txt --ctx 69632 --max-new 16 --kv int8 > build\_I64k_int8.txt 2>&1
echo l64k done
echo ALLDONE
