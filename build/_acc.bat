@echo off
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe
cd /d D:\ninfer-hip-migrate
del build\_acc.txt 2>nul
echo === int4 === >> build\_acc.txt
cmd /c "set NINFER_PROFILE_DECODE=1&& D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 96 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --no-graph >> build\_acc.txt 2>&1"
echo === bf16 === >> build\_acc.txt
cmd /c "set NINFER_PROFILE_DECODE=1&& D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 96 --kv bf16 --spec mtp --draft-tokens 2 --no-graph >> build\_acc.txt 2>&1"
echo ACC_DONE >> build\_acc.txt