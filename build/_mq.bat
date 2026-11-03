@echo off
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe
cd /d D:\ninfer-hip-migrate
echo === A vector (baseline) === >> build\_mq.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_mq.txt 2>&1"
echo === B mmq IQ3_S === >> build\_mq.txt
set NINFER_MMQ_IQ3S=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_mq.txt 2>&1"
echo MQ_DONE >> build\_mq.txt