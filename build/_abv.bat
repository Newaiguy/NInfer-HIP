@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
echo === ab_base ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --spec mtp --draft-tokens 2 > build\_ABV_base.txt 2>&1
set NINFER_SKIP_MLP=1
echo === ab_nomlp ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --spec mtp --draft-tokens 2 > build\_ABV_nomlp.txt 2>&1
set NINFER_SKIP_MLP=
set NINFER_SKIP_GDNPROJ=1
echo === ab_nogdnproj ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --spec mtp --draft-tokens 2 > build\_ABV_nogdnproj.txt 2>&1
set NINFER_SKIP_GDNPROJ=
set NINFER_SKIP_ATTN_SIMT=1
echo === ab_noattn ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --spec mtp --draft-tokens 2 > build\_ABV_noattn.txt 2>&1
set NINFER_SKIP_ATTN_SIMT=
set NINFER_SKIP_GDN=1
echo === ab_nogdn ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --spec mtp --draft-tokens 2 > build\_ABV_nogdn.txt 2>&1
set NINFER_SKIP_GDN=
echo ALLDONE