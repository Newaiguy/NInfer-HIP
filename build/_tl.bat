@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt0.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_TG0.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt0.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_TL0.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt1.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_TG1.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt1.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_TL1.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt2.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_TG2.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt2.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_TL2.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt3.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_TG3.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt3.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_TL3.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt4.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_TG4.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt4.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_TL4.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt6.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_TG6.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt6.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_TL6.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt8.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_TG8.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt8.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_TL8.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt12.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_TG12.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_wt12.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_TL12.txt 2>&1
echo ALLDONE