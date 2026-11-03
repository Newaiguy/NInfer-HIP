@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === A: ctx131072 chunk512 ===
set NINFER_PREFILL_CHUNK=512
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_ctx131_ch512.txt 2>&1
echo === B: ctx131072 chunk256 ===
set NINFER_PREFILL_CHUNK=256
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_ctx131_ch256.txt 2>&1
echo === C: ctx32768 chunk1024 baseline ===
set NINFER_PREFILL_CHUNK=1024
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 > build\_ctx32_ch1024.txt 2>&1
echo ALLDONE