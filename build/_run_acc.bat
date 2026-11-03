@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_TRACE=1
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %MOD% --tasks tasks_ascii.txt --ctx 16384 --max-new 24 --kv rk4v4-e8 > build\_acc_ar.txt 2>&1
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %MOD% --tasks tasks_ascii.txt --ctx 16384 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 3 > build\_acc_mtp3.txt 2>&1
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %MOD% --tasks tasks_ascii.txt --ctx 16384 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_acc_mtp1.txt 2>&1
echo ACCDONE
