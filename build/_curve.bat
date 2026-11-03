@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
set LOG=build\_curve.txt
echo ===steady-state AR vs MTP curve===> %LOG%
echo --- AR_3kL --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 96 --kv rk4v4-e8 >> %LOG% 2>&1
echo --- AR_8kL --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp8kL.txt --ctx 16384 --max-new 96 --kv rk4v4-e8 >> %LOG% 2>&1
echo --- AR_32kL --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp32kL.txt --ctx 49152 --max-new 96 --kv rk4v4-e8 >> %LOG% 2>&1
echo --- AR_64kL --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64kL.txt --ctx 65536 --max-new 96 --kv rk4v4-e8 >> %LOG% 2>&1
echo --- MT2_128kL --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_true128kL.txt --ctx 131072 --max-new 96 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> %LOG% 2>&1
echo --- AR_128kL --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_true128kL.txt --ctx 131072 --max-new 96 --kv rk4v4-e8 >> %LOG% 2>&1
echo DONE_CURVE