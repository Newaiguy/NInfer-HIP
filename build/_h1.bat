@echo off
cd /d D:\ninfer-hip-migrate
copy /y build_nordc\ninfer_hip.lib.g5 build_nordc\ninfer_hip.lib > nul
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build\_gz\ops_softmax_attention_dense_causal_cache_decode_t1_wmma_launch.cu.o
echo AR_REPLACE_DONE
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo LINK_RC=%ERRORLEVEL%
copy /y build\infer_mini_nordc.exe build\probe_h1.exe > nul
echo ===H1 8K===
python probe_rebuilt\run_capture.py build\probe_h1.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===H1 96K===
python probe_rebuilt\run_capture.py build\probe_h1.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo DONE_H1