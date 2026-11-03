@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
echo === 128K needle ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_K_128.txt 2>&1
echo === MTP 32K bf16 dw2 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 48 --kv bf16 --spec mtp --draft-tokens 2 > build\_M_32b2.txt 2>&1
echo === MTP 48K int4 dw2 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 2 > build\_M_48.txt 2>&1
echo === MTP 96K int4 dw2 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp128km.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 2 > build\_M_96.txt 2>&1
echo ALLDONE