@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set EXE=build\infer_mini_nordc.exe
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===REG-8K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===REG-ZH===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_zh_small.txt --ctx 2048 --max-new 48 --kv rk4v4-e8
echo ===REG-32K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
echo ===REG-48K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8
echo ===REG-64K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 12 --kv rk4v4-e8
echo ===REG-FW64K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_fw64k.txt --ctx 65536 --max-new 2 --kv rk4v4-e8
echo ===REG-96K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_fw96k.txt --ctx 98304 --max-new 2 --kv rk4v4-e8
echo ===REG-126K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8
echo ===REG-MTP3K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2
echo ===REG-MTP32K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp32kL.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 2
echo REGDONE