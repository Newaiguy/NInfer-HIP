@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_rec10.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_ID3.txt 2>&1
echo TOK3_DONE
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_rec10.txt -no-cnv -n 40 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LC4.txt 2>&1
echo LC4_DONE
echo ALLDONE