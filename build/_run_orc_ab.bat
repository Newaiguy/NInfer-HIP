@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ORACLE_LOOP=16
echo ==== draft-oracle baseline ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose30k.txt --ctx 40960 --max-new 4 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_orc_ab_base.txt 2>&1
timeout /t 25 /nobreak > nul
set NINFER_MTP_PACKED_FINAL=1
echo ==== draft-oracle packed-final ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose30k.txt --ctx 40960 --max-new 4 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_orc_ab_packed.txt 2>&1
timeout /t 25 /nobreak > nul
set NINFER_MTP_PACKED_FINAL=
set NINFER_MTP_DIRECT_ATTN=1
echo ==== draft-oracle direct-attn ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose30k.txt --ctx 40960 --max-new 4 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_orc_ab_direct.txt 2>&1
echo DONE
