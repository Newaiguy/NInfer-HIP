@echo off
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe
cd /d D:\ninfer-hip-migrate
echo === AR === >> build\_sp7.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8  >> build\_sp7.txt 2>&1"
echo === DW2 === >> build\_sp7.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_sp7.txt 2>&1"
echo === DW2b === >> build\_sp7.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_sp7.txt 2>&1"
echo === CP32L-dw2 === >> build\_sp7.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp32kL.txt --ctx 49152 --max-new 48 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_sp7.txt 2>&1"
echo === 12K-dw2 === >> build\_sp7.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_sp7.txt 2>&1"
echo === CP8KM === >> build\_sp7.txt
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8  >> build\_sp7.txt 2>&1"
echo SP7_DONE >> build\_sp7.txt