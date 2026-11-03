@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PREFILL_CHUNK=1024
echo === D: ctx131072 kvcap32768 chunk1024 ===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --kvcap 32768 --max-new 16 --kv rk4v4-e8 > build\_kvcap32_ch1024.txt 2>&1
echo === F: ctx65536 chunk1024 ===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 > build\_ctx64_ch1024.txt 2>&1
echo === H: ctx131072 kvcap32768 chunk256 ===
set NINFER_PREFILL_CHUNK=256
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --kvcap 32768 --max-new 16 --kv rk4v4-e8 > build\_kvcap32_ch256.txt 2>&1
echo ALLDONE