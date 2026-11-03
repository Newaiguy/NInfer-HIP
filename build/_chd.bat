@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RC=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe

echo ===arm1 8k ctx16384===
%RC% %ART% --tasks build\tasks_cp8km.txt --ctx 16384 --max-new 24 --kv rk4v4-e8
echo ===arm2 32k ctx32768===
%RC% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 12 --kv rk4v4-e8
echo ===arm3 65k ctx65536===
%RC% %ART% --tasks tasks_fw64k.txt --ctx 65536 --max-new 12 --kv rk4v4-e8
echo ===arm4 96k ctx98304===
%RC% %ART% --tasks tasks_fw96k.txt --ctx 98304 --max-new 12 --kv rk4v4-e8
echo ===arm5 126k ctx131072===
%RC% %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8
echo ALLDONE_CHD
