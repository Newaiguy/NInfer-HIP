@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
set NINFER_ALLOC_LOG=1
echo ===layout series===> build\_ly.txt
set NINFER_DUMMY_MB=
set NINFER_PREALLOC_MB=
echo --- A1_ctx131072_t3k --- >> build\_ly.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_ly.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_PREALLOC_MB=
echo --- A2_ctx131072_t3k --- >> build\_ly.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_ly.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_PREALLOC_MB=
echo --- A3_ctx65536_t3k --- >> build\_ly.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_ly.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_PREALLOC_MB=
set NINFER_DUMMY_MB=256
echo --- B1_dummy256 --- >> build\_ly.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_ly.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_PREALLOC_MB=
set NINFER_DUMMY_MB=512
echo --- B2_dummy512 --- >> build\_ly.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_ly.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_PREALLOC_MB=
set NINFER_DUMMY_MB=896
echo --- B3_dummy896 --- >> build\_ly.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_ly.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_PREALLOC_MB=
echo --- A4_ctx131072_t3k --- >> build\_ly.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_ly.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_PREALLOC_MB=
echo --- C1_ctx131072_c48k --- >> build\_ly.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> build\_ly.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_PREALLOC_MB=
echo --- C2_ctx65536_c48k --- >> build\_ly.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 12 --kv rk4v4-e8 >> build\_ly.txt 2>&1
echo DONE_LY