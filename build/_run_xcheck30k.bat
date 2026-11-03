@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_XCHECK=1
echo ==== 30k xcheck ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose30k.txt --ctx 40960 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 1 --no-graph > build\_xcheck30k.txt 2>&1
echo DONE
