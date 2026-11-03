@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
set LOG=build\_sp.txt
echo ===splits + mtp cliff===> %LOG%
set NINFER_SIMT_SPLITS=
set NINFER_MTP_INGRESSDBG=
set NINFER_SIMT_SPLITS=16
echo --- S16 --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> %LOG% 2>&1
set NINFER_SIMT_SPLITS=
set NINFER_MTP_INGRESSDBG=
set NINFER_SIMT_SPLITS=64
echo --- S64 --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> %LOG% 2>&1
set NINFER_SIMT_SPLITS=
set NINFER_MTP_INGRESSDBG=
set NINFER_SIMT_SPLITS=128
echo --- S128 --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> %LOG% 2>&1
set NINFER_SIMT_SPLITS=
set NINFER_MTP_INGRESSDBG=
set NINFER_MTP_INGRESSDBG=1
echo --- MTP2_48k --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> %LOG% 2>&1
set NINFER_SIMT_SPLITS=
set NINFER_MTP_INGRESSDBG=
set NINFER_MTP_INGRESSDBG=1
echo --- MTP2_96k --- >> %LOG%
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_cp96km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> %LOG% 2>&1
echo DONE_SP