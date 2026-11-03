
import io
filler=[
"The garden was quiet in the early morning light.",
"She wrote the letter slowly and sealed it with wax.",
]
V={}
V['lean0']="<|im_start|>user\n"+"\n".join(filler[0:1])+"\nThe secret word is kumquat.\nQuestion: What is the secret word?\n<|im_end|>\n<|im_start|>assistant\n"
V['lean1']="<|im_start|>user\nThe secret word is kumquat.\nQuestion: What is the secret word?\n<|im_end|>\n<|im_start|>assistant\n"
V['lean2']="<|im_start|>user\n"+"\n".join(filler)+"\nThe secret word is kumquat.\nQuestion: What is the secret word?\n<|im_end|>\n<|im_start|>assistant\n"
for k,v in V.items():
    io.open('D:/ninfer-hip-migrate/build/p_%s.txt'%k,'wb').write(v.encode('utf-8'))
print(list(V))
