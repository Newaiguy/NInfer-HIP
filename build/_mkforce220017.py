
import io
filler=[
"The garden was quiet in the early morning light.",
"She wrote the letter slowly and sealed it with wax.",
"The old bridge crosses the river near the mill.",
"Rain fell on the roof for most of the afternoon.",
"Two cats slept on the warm stones by the door.",
"The train arrived ten minutes behind schedule.",
]
A=[0,1,2,4,8,16]
for a in A:
    lines=[filler[i%6] for i in range(4)]
    lines.append("The secret word is kumquat.")
    lines += [filler[i%6] for i in range(a)]
    lines.append("Question: What is the secret word?")
    body="\n".join(lines)
    txt="<|im_start|>user\n"+body+"\n<|im_end|>\n<|im_start|>assistant\nThe secret word is"
    io.open('D:/ninfer-hip-migrate/build/p_fo%d.txt'%a,'wb').write(txt.encode('utf-8'))
print('built')
