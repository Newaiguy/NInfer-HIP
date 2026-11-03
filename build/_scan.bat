@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===S1 fw96k ctx98304===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo ===S2 fw112k ctx114688===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_fw112k.txt --ctx 114688 --max-new 16 --kv rk4v4-e8
echo DONE_SCAN