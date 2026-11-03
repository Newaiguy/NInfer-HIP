
import io
filler=[
"The garden was quiet in the early morning light.",
"She wrote the letter slowly and sealed it with wax.",
"The old bridge crosses the river near the mill.",
"Rain fell on the roof for most of the afternoon.",
"Two cats slept on the warm stones by the door.",
"The train arrived ten minutes behind schedule.",
]
needle="The secret word is kumquat."
AFTER=[0,1,2,3,4,6,8,12]
for a in AFTER:
    body=[filler[i%6] for i in range(8)]
    body.append(needle)
    body+= [filler[i%6] for i in range(a)]
    body.append("Question: What is the secret word? Answer with one word.")
    body.append("Answer:")
    txt="\n".join(body)
    io.open('D:/ninfer-hip-migrate/build/p_win%d.txt'%a,'wb').write(txt.encode('utf-8'))
print('built')
