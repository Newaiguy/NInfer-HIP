@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_MTP_DEBUG=1
set NINFER_VERIFY_SIMT=0

echo === t500 dw1 simt_off ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_t500.txt --ctx 8192 --max-new 8 --kv bf16 --no-graph --spec mtp --draft-tokens 1 > build\_simtoff_500.txt 2>&1

echo === short dw3 simt_off ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_short.txt --ctx 32768 --max-new 8 --kv bf16 --no-graph --spec mtp --draft-tokens 3 > build\_simtoff_5642.txt 2>&1

echo ALLDONE