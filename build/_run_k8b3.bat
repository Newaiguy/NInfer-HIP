@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_LOGIT_PROBE=1
set NINFER_KINT8_BF16=
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 4 --kv int8 > build\_p500_s8.txt 2>&1
echo p500-s8 done
set NINFER_KINT8_BF16=1
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 4 --kv int8 > build\_p500_k8b.txt 2>&1
echo p500-k8b done
echo ALLDONE
