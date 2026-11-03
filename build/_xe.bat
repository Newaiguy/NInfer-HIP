@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IE0_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_XE0.txt 2>&1
echo X_0_DONE
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IE12_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_XE12.txt 2>&1
echo X_12_DONE
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IE24_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_XE24.txt 2>&1
echo X_24_DONE
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IE36_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_XE36.txt 2>&1
echo X_36_DONE
echo ALLDONE