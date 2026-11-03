@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===NA_126k_AR===
set "NINFER_STEP_T=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_true128kL.txt
set "NINFER_STEP_T="
echo ===NB_48k_dw2_base===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
echo ===NC_48k_dw2_mt85===
set "NINFER_MT_SPLITS=85"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
set "NINFER_MT_SPLITS=32"
echo ===ND_48k_dw2_mt32===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
set "NINFER_MT_SPLITS="
set "NINFER_MT_BATCH=0"
echo ===NE_48k_dw2_mtbatch0===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 65536 --kv rk4v4-e8 --max-new 24 --tasks tasks_cp64kL.txt --spec mtp --draft-tokens 2
echo ALLDONE_NB