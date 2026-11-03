@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_ATTN_XCHECK=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --ids build\_OG0_raw.txt --ctx 4096 --max-new 6 --kv bf16 --no-graph > build\_XR0.txt 2>&1
echo ALLDONE