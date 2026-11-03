@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
if not exist build_nordc\ninfer_hip.lib.goldbak copy build_nordc\ninfer_hip.lib build_nordc\ninfer_hip.lib.goldbak > nul
D:\anaconda3\python.exe probe_rebuilt\full_rebuild.py > build\_full1.log 2>&1
echo FULL_RC=%ERRORLEVEL%
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo DONE_FULL1