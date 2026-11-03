@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_TRACE=1
set EXE=build\zz4.exe
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 3 > build\_mtp_i4_dw3.txt 2>&1
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 --spec dflash2 --draft-tokens 4 > build\_mtp_i4_df4.txt 2>&1
echo MTPDONE
