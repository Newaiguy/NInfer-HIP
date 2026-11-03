@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_DEBUG=1
set NINFER_MTP_TRACE=1
set EXE=build\ninfer_mini_nordc.exe
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo === A: ORACLE (COL_BACK=1), q6k dequant path ===
set NINFER_MTP_COL_BACK=1
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_t500.txt --ctx 4096 --max-new 4 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 1 > build\_q6d_cb1.txt 2>&1
set NINFER_MTP_COL_BACK=
echo === B: acceptance dw3, short ctx ===
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_t500.txt --ctx 4096 --max-new 12 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 3 > build\_q6d_dw3.txt 2>&1
echo === C: 32K acceptance (graph on) ===
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 3 > build\_q6d_32k.txt 2>&1
echo DONE
