
import io
words=["apple","bridge","candle","desert","engine","forest","guitar","harbor","island","jacket",
       "kettle","ladder","magnet","needle","orange","pencil","quartz","rocket","silver","tunnel"]
def body():
    return ['Record %d says the word is %s.'%(i+1,w) for i,w in enumerate(words)]
for k in (1,5,10,15,20):
    lines=body()
    q="What word does Record %d give? Answer with one word."%k
    out=['###ID rec%d'%k,'']+lines+['',q,'']
    io.open('D:/ninfer-hip-migrate/tasks_rec%d.txt'%k,'wb').write(('\n'.join(out)).encode('utf-8'))
print('ok')
