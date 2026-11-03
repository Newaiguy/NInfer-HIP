@echo off
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ATTN_WINDOW=0
set NINFER_MTP_TEACHER=1
cd /d D:\ninfer-hip-migrate
echo ==== 61k teacher ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose61k.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_pr61_teach.txt 2>&1
echo ==== 122k teacher ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose128k.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_pr122_teach.txt 2>&1
echo DONE
