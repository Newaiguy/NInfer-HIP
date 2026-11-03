@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_LG2_lean0_raw.txt --ctx 4096 --max-new 30 --kv bf16 > D:\ninfer-hip-migrate\build\_LX2_lean0.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_LG2_lean1_raw.txt --ctx 4096 --max-new 30 --kv bf16 > D:\ninfer-hip-migrate\build\_LX2_lean1.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_LG2_lean2_raw.txt --ctx 4096 --max-new 30 --kv bf16 > D:\ninfer-hip-migrate\build\_LX2_lean2.txt 2>&1
echo ALLDONE