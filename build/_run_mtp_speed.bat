@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_TRACE=1
echo === short dw4 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 8192 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 4 > build\_sp_short.txt 2>&1
echo === 32k dw3 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 3 > build\_sp_32k.txt 2>&1
echo DONE
