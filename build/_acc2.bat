@echo off
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe
cd /d D:\ninfer-hip-migrate
del build\_acc2.txt 2>nul
echo === dw1-12k === >> build\_acc2.txt
cmd /c "set NINFER_PROFILE_DECODE=1&& D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 96 --kv rk4v4-e8 --spec mtp --draft-tokens 1 --no-graph >> build\_acc2.txt 2>&1"
echo === dw2-12k === >> build\_acc2.txt
cmd /c "set NINFER_PROFILE_DECODE=1&& D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 96 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --no-graph >> build\_acc2.txt 2>&1"
echo === AR-12k === >> build\_acc2.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 64 --kv rk4v4-e8 >> build\_acc2.txt 2>&1"
echo ACC2_DONE >> build\_acc2.txt