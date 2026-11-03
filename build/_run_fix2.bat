@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === C1: 128K chunk256 ===
set NINFER_PREFILL_CHUNK=256
python probe_rebuilt\run_capture.py build\zz2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_fix_128k_c256.txt 2>&1
echo === C2: 128K chunk512 ===
set NINFER_PREFILL_CHUNK=512
python probe_rebuilt\run_capture.py build\zz2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_fix_128k_c512.txt 2>&1
echo === C3: 64K corpus ctx131072 chunk1024 ===
set NINFER_PREFILL_CHUNK=1024
python probe_rebuilt\run_capture.py build\zz2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_64k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_fix_64k_ctx128.txt 2>&1
echo ALLDONE
