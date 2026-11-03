@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===sacrificial dummy at ctx131072===> build\_sd.txt
echo --- t3k dummy=0MB --- >> build\_sd.txt
set NINFER_DUMMY_MB=
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_sd.txt 2>&1
echo --- t3k dummy=256MB --- >> build\_sd.txt
set NINFER_DUMMY_MB=256
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_sd.txt 2>&1
echo --- t3k dummy=512MB --- >> build\_sd.txt
set NINFER_DUMMY_MB=512
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_sd.txt 2>&1
echo --- t3k dummy=768MB --- >> build\_sd.txt
set NINFER_DUMMY_MB=768
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_sd.txt 2>&1
echo --- t3k dummy=1024MB --- >> build\_sd.txt
set NINFER_DUMMY_MB=1024
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_sd.txt 2>&1
echo --- c48k dummy=0MB --- >> build\_sd.txt
set NINFER_DUMMY_MB=
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_sd.txt 2>&1
echo --- c48k dummy=256MB --- >> build\_sd.txt
set NINFER_DUMMY_MB=256
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_sd.txt 2>&1
echo --- c48k dummy=512MB --- >> build\_sd.txt
set NINFER_DUMMY_MB=512
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_sd.txt 2>&1
echo --- c48k dummy=768MB --- >> build\_sd.txt
set NINFER_DUMMY_MB=768
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_sd.txt 2>&1
echo --- c48k dummy=1024MB --- >> build\_sd.txt
set NINFER_DUMMY_MB=1024
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_sd.txt 2>&1
echo DONE_SDBAT