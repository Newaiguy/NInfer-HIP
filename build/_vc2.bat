@echo off
cd /d D:\ninfer-hip-migrate
echo === TOUCH-PRE === >> build\_vc2.txt
cmd /c "set NINFER_VRAM_CEILING=pre&& set NINFER_VRAM_TOUCH=1&& D:\anaconda3\python.exe probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_zh_small.txt --ctx 2048 --max-new 2 --kv rk4v4-e8 >> build\_vc2.txt 2>&1"
echo VC2_DONE >> build\_vc2.txt