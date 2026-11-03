@echo off
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ATTN_WINDOW=0
cd /d D:\ninfer-hip-migrate
echo ==== 30k ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose30k.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_pr30_dw1.txt 2>&1
echo ==== 61k ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose61k.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_pr61_dw1.txt 2>&1
echo ==== 91k ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose91k.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_pr91_dw1.txt 2>&1
echo DONE
