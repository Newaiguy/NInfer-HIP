import subprocess,time,os
exe=r'D:\Qwen3-27B-Deploy-migrate\llama-hip-official\llama-cli.exe'
model=r'S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
cmd=[exe,'-m',model,'-ngl','99','-c','8192','-n','1200','--temp','0','--reasoning','on','--jinja','--no-display-prompt','-p','重新给我写一首七言律诗，以咏梅为题']
t=time.time()
r=subprocess.run(cmd,capture_output=True,timeout=1200)
out=r.stdout.decode('utf-8','replace'); err=r.stderr.decode('utf-8','replace')
open(r'D:\ninfer-hip-migrate\build\_llthink.txt','w',encoding='utf-8').write(out+'\n=====STDERR=====\n'+err[-3000:])
print('elapsed %.1f'%(time.time()-t),'rc',r.returncode,'outchars',len(out))
tail=err.strip().splitlines()[-6:]
print('\n'.join(tail))
print('has think close:', '</think>' in out, 'think open:', '<think>' in out)