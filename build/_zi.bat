@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===zero-init vs lazy residency @ctx131072===> build\_zi.txt
set NINFER_KV_ZERO_INIT=
echo --- A1 zi=ON ctx131072 --- >> build\_zi.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_zi.txt 2>&1
echo --- B1 zi=OFF ctx131072 --- >> build\_zi.txt
set NINFER_KV_ZERO_INIT=0
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_zi.txt 2>&1
echo --- B2 zi=OFF ctx131072 --- >> build\_zi.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_zi.txt 2>&1
echo --- A2 zi=ON ctx131072 --- >> build\_zi.txt
set NINFER_KV_ZERO_INIT=
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_zi.txt 2>&1
echo --- A3 zi=ON ctx65536 (control fast) --- >> build\_zi.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_zi.txt 2>&1
echo DONE_ZI