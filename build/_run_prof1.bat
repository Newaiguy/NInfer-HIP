@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_VERIFY=1
set NINFER_PROFILE_DECODE=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 32768 --max-new 24 --kv bf16 --no-graph --spec mtp --draft-tokens 1 > build\_prof_dw1.txt 2>&1
echo RUN1DONE
set NINFER_PROFILE_VERIFY=
set NINFER_PROFILE_DECODE=
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 32768 --max-new 24 --kv bf16 --no-graph > build\_prof_ar.txt 2>&1
echo RUN2DONE
echo ALLDONE
