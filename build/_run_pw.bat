@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_ATTN_PROMPT_WMMA=0
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 40 --kv int8 > build\_I12k_i8_nopw.txt 2>&1
echo leg1-12k-int8-nopw done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 40 --kv int8 > build\_I12k_i8_nopw2.txt 2>&1
echo leg2-12k-int8-nopw-repeat done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_long.txt --ctx 40960 --max-new 32 --kv int8 > build\_I31k_i8_nopw.txt 2>&1
echo leg3-31k-int8-nopw done
echo ALLDONE