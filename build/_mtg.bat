@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
set LOG=build\_mtg.txt
echo ===MTP graph-vs-nograph curve===> %LOG%
echo --- G_3k --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3kL.txt --ctx 8192 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --max-new 96 >> %LOG% 2>&1
echo --- G_8k --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp8kL.txt --ctx 16384 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --max-new 96 >> %LOG% 2>&1
echo --- G_32k --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp32kL.txt --ctx 49152 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --max-new 96 >> %LOG% 2>&1
echo --- G_48k --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64kL.txt --ctx 65536 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --max-new 96 >> %LOG% 2>&1
echo DONE_MTG