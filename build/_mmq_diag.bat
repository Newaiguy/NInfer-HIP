@echo off
cd /d D:\ninfer-hip-migrate
call build\_rebuild_g.bat ops\linear\gguf\ggml_bridge.cu
set NINFER_MMQ_DIAG=1
set NINFER_MMQ_IQ3S=1
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_zh_small.txt --ctx 2048 --kv rk4v4-e8 --max-new 4 > build\_diag_type.txt 2>&1
echo DIAG_DONE