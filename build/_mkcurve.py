src='D:/ninfer-hip-migrate/tasks_true128kL.txt'
raw=open(src,'rb').read().decode('utf-8',errors='replace')
lines=raw.split('\n')
tail=[l for l in lines if l.startswith('Question:') or l.startswith('Answer:')]
body_lines=[l for l in lines if not l.startswith('Question:') and not l.startswith('Answer:') and l.strip() and not l.startswith('#')]
body='\n'.join(body_lines)+'\n'
for tok,name in [(64000,'tasks_c64000.txt'),(80000,'tasks_c80000.txt'),(96000,'tasks_c96000.txt')]:
    target=int(tok/0.2430)
    big='###ID curve\n'
    while len(big.encode('utf-8'))<target+200: big+=body
    b=big.encode('utf-8')[:target]
    while True:
        try: b.decode('utf-8'); break
        except UnicodeDecodeError: b=b[:-1]
    txt=b.decode('utf-8').rstrip()+'\n'+tail[0]+'\n'+tail[1]+'\n'
    open('D:/ninfer-hip-migrate/'+name,'wb').write(txt.encode('utf-8'))
    print(name,'bytes',len(txt.encode('utf-8')))
