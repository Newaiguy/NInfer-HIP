@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_WG_kumquat_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_WX_kumquat.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_WG_pineapple_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_WX_pineapple.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_WG_zephyr_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_WX_zephyr.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_WG_tangerine_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_WX_tangerine.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_WG_kumquat_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_WV_kumquat.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_WG_pineapple_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_WV_pineapple.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_WG_zephyr_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_WV_zephyr.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_WG_tangerine_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_WV_tangerine.txt 2>&1
echo ALLDONE