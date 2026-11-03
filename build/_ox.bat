@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_OG0_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_OX0.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_OG1_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_OX1.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_OG2_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_OX2.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_OG4_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_OX4.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_OG8_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_OX8.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_OG16_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_OX16.txt 2>&1
echo ALLDONE