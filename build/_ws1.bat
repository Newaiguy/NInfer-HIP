@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set NINFER_SPLIT_CTAS_PER_SM=4
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 12 --kv rk4v4-e8 > build\_WS_48c4.txt 2>&1
set NINFER_SPLIT_CTAS_PER_SM=8
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 12 --kv rk4v4-e8 > build\_WS_48c8.txt 2>&1
set NINFER_SKIP_ATTN_SIMT=1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 12 --kv rk4v4-e8 > build\_WS_48sk.txt 2>&1
set NINFER_SKIP_ATTN_SIMT=
set NINFER_SPLIT_CTAS_PER_SM=4
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp128km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 > build\_WS_96c4.txt 2>&1
set NINFER_SPLIT_CTAS_PER_SM=8
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp128km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 > build\_WS_96c8.txt 2>&1
echo ALLDONE