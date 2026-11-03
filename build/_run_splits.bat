@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo === s16 graph ===
set NINFER_SIMT_SPLITS=16
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_h_s16.txt 2>&1
echo === s16 nog ===
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 --no-graph > build\_h_s16n.txt 2>&1
echo === s8 graph ===
set NINFER_SIMT_SPLITS=8
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_h_s8.txt 2>&1
echo === s32 ctl ===
set NINFER_SIMT_SPLITS=32
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_h_s32.txt 2>&1
echo ALLDONE
