@echo off
setlocal
set LL=D:\Qwen3-27B-Deploy-migrate\llama-hip-official\llama-completion.exe
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
cd /d D:\ninfer-hip-migrate
echo ===A_126k_ctx131072_LOOSE===
%LL% -m %M% -f build\p_126k.txt -no-cnv -n 32 --temp 0 --top-k 1 -c 131072 -ngl 99 --no-warmup --no-display-prompt -ctk q4_0 -ctv q4_0 -fa on
echo rc_A=%ERRORLEVEL%
echo ===B_126k_ctx126464_TIGHT===
%LL% -m %M% -f build\p_126k.txt -no-cnv -n 32 --temp 0 --top-k 1 -c 126464 -ngl 99 --no-warmup --no-display-prompt -ctk q4_0 -ctv q4_0 -fa on
echo rc_B=%ERRORLEVEL%
echo ===C_65k_ctx65536_TIGHT===
%LL% -m %M% -f build\p_64k.txt -no-cnv -n 32 --temp 0 --top-k 1 -c 65536 -ngl 99 --no-warmup --no-display-prompt -ctk q4_0 -ctv q4_0 -fa on
echo rc_C=%ERRORLEVEL%
echo ===D_4k_control===
%LL% -m %M% -f build\p_ben300.txt -no-cnv -n 24 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt -ctk q4_0 -ctv q4_0 -fa on
echo rc_D=%ERRORLEVEL%
echo ALLDONE_LL5