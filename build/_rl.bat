@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar0.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_RG0.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar0.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_RL0.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar2.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_RG2.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar2.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_RL2.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar4.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_RG4.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar4.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_RL4.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar8.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_RG8.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar8.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_RL8.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar16.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_RG16.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar16.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_RL16.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar24.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_RG24.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ar24.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_RL24.txt 2>&1
echo ALLDONE