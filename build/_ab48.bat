@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RUN=python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 8 --kv rk4v4-e8 --no-graph
echo == base
%RUN% > build\_AB_base.txt 2>&1
set NINFER_SKIP_ATTN_SIMT=1
echo == skip_attn
%RUN% > build\_AB_noattn.txt 2>&1
set NINFER_SKIP_ATTN_SIMT=
set NINFER_SKIP_MLP=1
echo == skip_mlp
%RUN% > build\_AB_nomlp.txt 2>&1
set NINFER_SKIP_MLP=
set NINFER_SKIP_GDN=1
echo == skip_gdn
%RUN% > build\_AB_nogdn.txt 2>&1
set NINFER_SKIP_GDN=
set NINFER_SKIP_GDNPROJ=1
echo == skip_gdnproj
%RUN% > build\_AB_nogdnproj.txt 2>&1
set NINFER_SKIP_GDNPROJ=
echo ALLDONE