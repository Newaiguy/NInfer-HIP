@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_TG0_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_TX0.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_TG1_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_TX1.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_TG2_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_TX2.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_TG3_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_TX3.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_TG4_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_TX4.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_TG6_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_TX6.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_TG8_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_TX8.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_TG12_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_TX12.txt 2>&1
echo ALLDONE