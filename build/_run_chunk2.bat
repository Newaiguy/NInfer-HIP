@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
echo === chunk128 ctx131072 32K corpus ===
set NINFER_PREFILL_CHUNK=128
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_ctx131_ch128_prof.txt 2>&1
echo === chunk384 ctx131072 32K corpus ===
set NINFER_PREFILL_CHUNK=384
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_ctx131_ch384.txt 2>&1
echo === chunk256 ctx131072 128K corpus TARGET ===
set NINFER_PREFILL_CHUNK=256
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_i4_128k_ch256.txt 2>&1
echo ALLDONE