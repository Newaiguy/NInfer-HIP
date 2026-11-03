@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===A_AR_ctx131072_short===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 64 --tasks tasks_t3k.txt --ctx 131072
echo ===B_MTP2_ctx131072_short===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 64 --tasks tasks_t3k.txt --ctx 131072 --spec mtp --draft-tokens 2
echo ===C_MTP2_ctx81920_short===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 64 --tasks tasks_t3k.txt --ctx 81920 --spec mtp --draft-tokens 2
echo ALLDONE_CFG