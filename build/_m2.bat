@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_MT_BATCH_DBG=1

echo ===E mtp2 batched 48k=== > build\_m2_E.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_m2_E.txt 2>&1

set NINFER_MT_BATCH=0
echo ===F mtp2 per-token 48k=== > build\_m2_F.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_m2_F.txt 2>&1

set NINFER_MT_BATCH=1
echo ===G mtp3 batched 48k=== > build\_m2_G.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 3 >> build\_m2_G.txt 2>&1

echo ===H ar 48k control=== > build\_m2_H.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 >> build\_m2_H.txt 2>&1

echo DONE_ALL
