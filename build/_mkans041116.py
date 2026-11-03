
import io
filler=[
"The garden was quiet in the early morning light.",
"She wrote the letter slowly and sealed it with wax.",
"The old bridge crosses the river near the mill.",
"Rain fell on the roof for most of the afternoon.",
"Two cats slept on the warm stones by the door.",
"The train arrived ten minutes behind schedule.",
]
NS=[0,1,2,3,4,6,8,10,14,20]
for n in NS:
    body=[filler[i%len(filler)] for i in range(n)]
    body.append("The secret word is kumquat.")
    body.append("Question: What is the secret word?")
    body.append("Answer:")
    txt="\n".join(body)
    io.open('D:/ninfer-hip-migrate/build/p_ans%d.txt'%n,'wb').write(txt.encode('utf-8'))
print(' '.join(str(x) for x in NS))
