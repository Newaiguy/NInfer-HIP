@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===M_dw2_base===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
echo ===M_dw2_mtbatch0===
set "NINFER_MT_BATCH=0"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
set "NINFER_MT_BATCH="
echo ===M_dw1===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 1
echo ===M_dw3===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 3
echo ALLDONE_MD