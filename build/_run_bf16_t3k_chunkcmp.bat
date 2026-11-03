@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === bf16 t3k chunk1024 ===
set NINFER_PREFILL_CHUNK=1024
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3k.txt --ctx 8192 --max-new 16 --kv bf16 > build\_bf16_t3k_c1024.txt 2>&1
echo === bf16 t3k chunk4096 ===
set NINFER_PREFILL_CHUNK=4096
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3k.txt --ctx 8192 --max-new 16 --kv bf16 > build\_bf16_t3k_c4096.txt 2>&1
echo ALLDONE