@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\old6.exe --arms 96k > build\_o96.out 2>&1"
echo DONE >> build\_o96.out
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build\_gz\models_qwen3_5_program_prefill.cpp.obj > build\_pd.log 2>&1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_pd.log 2>&1"
copy /y build\infer_mini_nordc.exe build\PD.exe > nul
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build_nordc\models_qwen3_5_program_prefill.cpp.obj >> build\_pd.log 2>&1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_pd.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\PD.exe --arms 128k > build\_pd.out 2>&1"
echo DONE >> build\_pd.out
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build\_gz\models_qwen3_5_execution_text.cpp.obj > build\_pe.log 2>&1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_pe.log 2>&1"
copy /y build\infer_mini_nordc.exe build\PE.exe > nul
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build_nordc\models_qwen3_5_execution_text.cpp.obj >> build\_pe.log 2>&1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_pe.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\PE.exe --arms 128k > build\_pe.out 2>&1"
echo DONE >> build\_pe.out