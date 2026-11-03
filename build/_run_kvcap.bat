@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=
echo === D: ctx131072 kvcap32768 chunk1024 (isolate pool vs envelope) ===
set NINFER_PREFILL_CHUNK=1024
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --kvcap 32768 --max-new 16 --kv rk4v4-e8 > build\_kvcap32_ch1024.txt 2>&1
echo === E: ctx32768 chunk256 (small ctx cost of small chunk) ===
set NINFER_PREFILL_CHUNK=256
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 > build\_ctx32_ch256.txt 2>&1
echo === F: ctx65536 chunk1024 (cliff location) ===
set NINFER_PREFILL_CHUNK=1024
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 > build\_ctx64_ch1024.txt 2>&1
echo === G: ctx98304 chunk1024 (cliff location 2) ===
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 98304 --max-new 16 --kv rk4v4-e8 > build\_ctx96_ch1024.txt 2>&1
echo ALLDONE