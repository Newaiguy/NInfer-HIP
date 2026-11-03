@echo off
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe
cd /d D:\ninfer-hip-migrate
echo === DFLASH2 === >> build\_chk3.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 24 --kv rk4v4-e8 --spec dflash2 --draft-tokens 3 >> build\_chk3.txt 2>&1"
echo === MTP dw2 === >> build\_chk3.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_chk3.txt 2>&1"
echo CHK3_DONE >> build\_chk3.txt