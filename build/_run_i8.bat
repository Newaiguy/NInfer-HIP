@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22k_instr.txt --ctx 40960 --max-new 40 --kv int8 > build\_I22k_int8.txt 2>&1
echo int8-22k done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22k_instr.txt --ctx 40960 --max-new 40 --kv fp8 > build\_I22k_fp8.txt 2>&1
echo fp8-22k done
echo ALLDONE
