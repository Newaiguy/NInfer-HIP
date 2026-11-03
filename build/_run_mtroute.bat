@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set EXE=build\ninfer_mini_nordc.exe
set MODEL=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_MTDBG=1
set NINFER_MTP_TDBG=1
python probe_rebuilt\run_capture.py %EXE% %MODEL% --tasks tasks_prose30k.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 --spec mtp --draft-tokens 1 --no-graph > build\_mtroute.txt 2>&1
echo done
