@echo off
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe
cd /d D:\ninfer-hip-migrate
set NINFER_DFLASH_DIAG=1
echo === DF2-d3 === >> build\_dg.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 32 --kv rk4v4-e8 --spec dflash2 --draft-tokens 3 >> build\_dg.txt 2>&1"
echo === DF2-d1 === >> build\_dg.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 32 --kv rk4v4-e8 --spec dflash2 --draft-tokens 1 >> build\_dg.txt 2>&1"
echo DG_DONE >> build\_dg.txt