
import io
filler=[
"The garden was quiet in the early morning light.",
"She wrote the letter slowly and sealed it with wax.",
"The old bridge crosses the river near the mill.",
"Rain fell on the roof for most of the afternoon.",
"Two cats slept on the warm stones by the door.",
"The train arrived ten minutes behind schedule.",
]
NS=[0,2,4,8,16,24]
for n in NS:
    body=[filler[i%len(filler)] for i in range(n)]
    body.append("Question: What is 17 + 26? Answer with the number only.")
    body.append("Answer:")
    txt="\n".join(body)
    io.open('D:/ninfer-hip-migrate/build/p_ar%d.txt'%n,'wb').write(txt.encode('utf-8'))
print('built')
