@echo off
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe
cd /d D:\ninfer-hip-migrate
set NINFER_DFLASH_IDS=1
echo === IDS-DBG === >> build\_di.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 12 --kv rk4v4-e8 --spec dflash2 --draft-tokens 3 >> build\_di.txt 2>&1"
echo DI_DONE >> build\_di.txt