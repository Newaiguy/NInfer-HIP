@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
set LOG=build\_mtp_prof.txt
set NINFER_PROFILE_DECODE=1
echo ===mtp round profile v2===> %LOG%
echo --- MT2_3kL_nograph --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 96 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --no-graph >> %LOG% 2>&1
echo --- MT2_8kL_nograph --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp8kL.txt --ctx 16384 --max-new 96 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --no-graph >> %LOG% 2>&1
echo --- MT2_32kL_nograph --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp32kL.txt --ctx 49152 --max-new 96 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --no-graph >> %LOG% 2>&1
echo DONE_MTPPROF