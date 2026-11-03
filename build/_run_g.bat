@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv int8 > build\_G14k_i8_rep1.txt 2>&1
echo int8-graph-rep1 done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv int8 > build\_G14k_i8_rep2.txt 2>&1
echo int8-graph-rep2 done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 20480 --max-new 16 --kv int8 > build\_G14k_i8_c20.txt 2>&1
echo int8-ctx20480 done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 81920 --max-new 16 --kv int8 > build\_G14k_i8_c80.txt 2>&1
echo int8-ctx81920 done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv rk4v4-e8 --no-graph > build\_G14k_i4_ng.txt 2>&1
echo int4-nograph done
echo ALLDONE