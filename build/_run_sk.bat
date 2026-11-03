@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_SKIP_ATTN_SIMT=1
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22k_instr.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_S22k_int4.txt 2>&1
echo skip-int4 done
echo ALLDONE
