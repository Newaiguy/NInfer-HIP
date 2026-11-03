@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set EXE=build\infer_mini_nordc.exe
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===R5B-8K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===R5B-32K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
echo ===R5B-48K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8
echo ===R5B-65K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_fw64k.txt --ctx 65536 --max-new 12 --kv rk4v4-e8
echo ===R5B-96K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_fw96k.txt --ctx 98304 --max-new 12 --kv rk4v4-e8
echo ===R5B-126K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8
echo ===R5B-MTP8K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2
echo R5BDONE