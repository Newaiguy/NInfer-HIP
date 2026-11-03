@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ORACLE_LOOP=128
echo === A: direct attn ===
set NINFER_MTP_DIRECT_ATTN=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii.txt --ctx 16384 --max-new 4 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 4 > build\_ac_direct.txt 2>&1
set NINFER_MTP_DIRECT_ATTN=
echo === B: packed final ===
set NINFER_MTP_PACKED_FINAL=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii.txt --ctx 16384 --max-new 4 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 4 > build\_ac_packed.txt 2>&1
set NINFER_MTP_PACKED_FINAL=
echo === C: skip attn ===
set NINFER_MTP_SKIP_ATTN=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii.txt --ctx 16384 --max-new 4 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 4 > build\_ac_skipattn.txt 2>&1
set NINFER_MTP_SKIP_ATTN=
echo DONE
