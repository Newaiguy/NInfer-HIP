@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_KV_DUMP=D:\ninfer-hip-migrate\build\_kvdA
set NINFER_KV_DUMP_SEQ=14
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv int8 > build\_DA.txt 2>&1
set NINFER_KV_DUMP=D:\ninfer-hip-migrate\build\_kvdB
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv int8 > build\_DB.txt 2>&1
echo ALLDONE