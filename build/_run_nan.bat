@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_NAN_TRIAGE=1
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22k_instr.txt --ctx 40960 --max-new 4 --kv rk4v4-e8 > build\_N22k_int4.txt 2>&1
echo int4 done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22k_instr.txt --ctx 40960 --max-new 4 --kv bf16 > build\_N22k_bf16.txt 2>&1
echo bf16 done
echo ALLDONE
