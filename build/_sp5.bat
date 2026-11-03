@echo off
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe
cd /d D:\ninfer-hip-migrate
echo === t3kL-AR === >> build\_sp5.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8  >> build\_sp5.txt 2>&1"
echo === t3kL-MTP-dw2 === >> build\_sp5.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_sp5.txt 2>&1"
echo === t3kL-DF2-d3 === >> build\_sp5.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec dflash2 --draft-tokens 3 >> build\_sp5.txt 2>&1"
echo === t3kL-DF2-d1 === >> build\_sp5.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec dflash2 --draft-tokens 1 >> build\_sp5.txt 2>&1"
echo === 12k-MTP-dw2 === >> build\_sp5.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_sp5.txt 2>&1"
echo SP_DONE >> build\_sp5.txt