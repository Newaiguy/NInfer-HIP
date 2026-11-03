@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
for %%d in (1 11 20) do (
  python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_needle_%%dk.txt --ctx 40960 --max-new 12 --kv rk4v4-e8 > build\_N%%dk_int4.txt 2>&1
  echo needle %%d int4 done
)
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_needle_20k.txt --ctx 40960 --max-new 12 --kv bf16 > build\_N20k_bf16.txt 2>&1
echo ALLDONE
