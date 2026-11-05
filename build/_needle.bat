cd /d D:\ninfer-hip-migrate
set NINFER_WINDOW_TRACE=1
echo ===A_full===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_needle.txt --ctx 262144 --max-new 16 --kv rk4v4-e8 > build\_needleA.txt 2>&1
echo ===B_sink===
set NINFER_SINK_TOKENS=2048
set NINFER_RESIDENT_TOKENS=10240
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_needle.txt --ctx 262144 --max-new 16 --kv rk4v4-e8 > build\_needleB.txt 2>&1
echo ===C_notail===
set NINFER_SINK_TOKENS=0
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_needle.txt --ctx 262144 --max-new 16 --kv rk4v4-e8 > build\_needleC.txt 2>&1
echo ===DONE===
