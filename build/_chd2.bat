@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RC=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe

echo ===armA 8k ctx16384 auto===
%RC% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 24 --kv rk4v4-e8
echo ===armB 126k ctx131072 chunk2048===
set NINFER_PREFILL_CHUNK=2048
%RC% %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8
set NINFER_PREFILL_CHUNK=
echo ALLDONE_CHD2
