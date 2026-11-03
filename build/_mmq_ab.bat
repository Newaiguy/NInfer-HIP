@echo off
cd /d D:\ninfer-hip-migrate
call build\_rebuild_g.bat ops\linear\gguf\ggml_bridge.cu
echo === ARM_A_baseline
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --kv rk4v4-e8 --max-new 12 > build\_ab_A.txt 2>&1
echo === ARM_B_mmq
set NINFER_MMQ_IQ3S=1
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --kv rk4v4-e8 --max-new 12 > build\_ab_B.txt 2>&1
echo MMQ_AB_DONE