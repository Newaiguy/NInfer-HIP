@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set EXE=build\ninfer_mini_nordc.exe
set MODEL=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_MTP_TDBG=1

echo ===C ATTN_SIMT=0 (skip multi-token) ===
set NINFER_ATTN_SIMT=0
python probe_rebuilt\run_capture.py %EXE% %MODEL% --tasks tasks_prose30k.txt --ctx 40960 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 1 --no-graph > build\_za_simtoff.txt 2>&1
set NINFER_ATTN_SIMT=

timeout /t 25 /nobreak > nul

echo ===D VERIFY_SIMT=0===
set NINFER_VERIFY_SIMT=0
python probe_rebuilt\run_capture.py %EXE% %MODEL% --tasks tasks_prose30k.txt --ctx 40960 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 1 --no-graph > build\_za_vsimtoff.txt 2>&1
set NINFER_VERIFY_SIMT=

echo done
