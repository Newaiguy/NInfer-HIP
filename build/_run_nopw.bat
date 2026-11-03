@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_INT4_PROMPT_WMMA=0
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22k_instr.txt --ctx 40960 --max-new 40 --kv rk4v4-e8 > build\_Q22k_nopw.txt 2>&1
echo 22k nopw done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_24k_instr.txt --ctx 40960 --max-new 40 --kv rk4v4-e8 > build\_Q24k_nopw.txt 2>&1
echo 24k nopw done
echo ALLDONE
