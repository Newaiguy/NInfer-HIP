@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===bf16 pool-size sweep, same prompt (5642)===> build\_bf.txt
echo --- bf16 ctx12288 --- >> build\_bf.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_short.txt --ctx 12288 --max-new 12 --kv bf16 >> build\_bf.txt 2>&1
echo --- bf16 ctx16384 --- >> build\_bf.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_short.txt --ctx 16384 --max-new 12 --kv bf16 >> build\_bf.txt 2>&1
echo --- bf16 ctx20480 --- >> build\_bf.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_short.txt --ctx 20480 --max-new 12 --kv bf16 >> build\_bf.txt 2>&1
echo --- bf16 ctx24576 --- >> build\_bf.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_short.txt --ctx 24576 --max-new 12 --kv bf16 >> build\_bf.txt 2>&1
echo DONE_BF