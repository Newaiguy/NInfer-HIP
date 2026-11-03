@echo off
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=build\H10.exe
echo ===base===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 48 --kv rk4v4-e8
set NINFER_SKIP_MLP=1
echo ===skipmlp===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 48 --kv rk4v4-e8
set NINFER_SKIP_MLP=
set NINFER_SKIP_GDNPROJ=1
echo ===skipgdnproj===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 48 --kv rk4v4-e8
set NINFER_SKIP_GDNPROJ=
echo ABL_DONE
