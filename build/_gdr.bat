@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear_attention\gated_delta_net\recurrent.cu > build\_gdr.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear_attention\gated_delta_net\recurrent.cu >> build\_gdr.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_gdr.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --arms 8k > build\_gdrgate.out 2>&1"
cmd /c "D:\anaconda3\python.exe build\_prov.py >> build\_gdr.log 2>&1"
echo ALLDONE_GDR >> build\_gdr.log