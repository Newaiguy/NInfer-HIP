@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
for %%n in (12k 20k 24k) do (
  python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_%%n_instr.txt --ctx 40960 --max-new 40 --kv rk4v4-e8 > build\_Q%%n_int4.txt 2>&1
  echo %%n int4 done
)
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_24k_instr.txt --ctx 40960 --max-new 40 --kv bf16 > build\_Q24k_bf16.txt 2>&1
echo ALLDONE
