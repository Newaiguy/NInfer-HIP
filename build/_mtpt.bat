@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 32768 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_M32k.txt 2>&1
echo MT1_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_M12k.txt 2>&1
echo MT2_DONE