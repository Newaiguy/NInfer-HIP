@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_tA.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_UGA.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_tA.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_ULA.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_tB.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_UGB.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_tB.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_ULB.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_tC.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_UGC.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_tC.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_ULC.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_tD.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_UGD.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_tD.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_ULD.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_tE.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_UGE.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_tE.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_ULE.txt 2>&1
echo ALLDONE