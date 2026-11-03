@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_sw_kumquat.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_WG_kumquat.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_sw_kumquat.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_WL_kumquat.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_sw_pineapple.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_WG_pineapple.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_sw_pineapple.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_WL_pineapple.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_sw_zephyr.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_WG_zephyr.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_sw_zephyr.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_WL_zephyr.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_sw_tangerine.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_WG_tangerine.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_sw_tangerine.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_WL_tangerine.txt 2>&1
echo ALLDONE