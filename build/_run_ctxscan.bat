@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PREFILL_CHUNK=1024
echo === A: ctx65536 chunk1024 ===
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 > build\_sc_ctx64_ch1024.txt 2>&1
echo === B: ctx98304 chunk1024 ===
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 98304 --max-new 16 --kv rk4v4-e8 > build\_sc_ctx96_ch1024.txt 2>&1
echo === C: ctx131072 chunk256 ===
set NINFER_PREFILL_CHUNK=256
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_sc_ctx128_ch256.txt 2>&1
echo ALLDONE
