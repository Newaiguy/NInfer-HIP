@echo off
cd /d D:\ninfer-hip-migrate
copy /y build_nordc\ninfer_hip.lib.goldbak build_nordc\ninfer_hip.lib > nul
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build\_gz\mini_main.obj
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo LINK_RC=%ERRORLEVEL%
copy /y build\infer_mini_nordc.exe build\probe_h7.exe > nul
python probe_rebuilt\run_capture.py build\probe_h7.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
python probe_rebuilt\run_capture.py build\probe_h7.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
python probe_rebuilt\run_capture.py build\probe_h7.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2
echo DONE_H7