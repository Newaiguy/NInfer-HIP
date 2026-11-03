@echo off
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe
cd /d D:\ninfer-hip-migrate
echo === cp8km === >> build\_reg2.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 24 --kv rk4v4-e8  >> build\_reg2.txt 2>&1"
echo === long === >> build\_reg2.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv rk4v4-e8  >> build\_reg2.txt 2>&1"
echo === cp64km === >> build\_reg2.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 24 --kv rk4v4-e8  >> build\_reg2.txt 2>&1"
echo === t3kL-dw2 === >> build\_reg2.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_reg2.txt 2>&1"
echo === cp32kL-dw2 === >> build\_reg2.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp32kL.txt --ctx 49152 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_reg2.txt 2>&1"
echo === dflash-cp8km === >> build\_reg2.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 48 --kv rk4v4-e8 --spec dflash2 --draft-tokens 3 >> build\_reg2.txt 2>&1"
echo REG2_DONE >> build\_reg2.txt