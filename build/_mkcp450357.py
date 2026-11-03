
import io
F=["The garden was quiet in the early morning light.","She wrote the letter slowly and sealed it with wax.","The old bridge crosses the river near the mill.","Rain fell on the roof for most of the afternoon."]
body="\n".join(F)+"\nRemember this code: 7F3K9Q.\nQuestion: What is the code?\n"
V={}
V['cp_t']="<|im_start|>user\n"+body+"<|im_end|>\n<|im_start|>assistant\n"
V['cp_r']=body+"Answer:"
V['cp_ft']="<|im_start|>user\n"+body+"<|im_end|>\n<|im_start|>assistant\nThe code is"
V['cp_fr']=body+"Answer:\nThe code is"
# needle with colon prefix variant
body2="\n".join(F)+"\nThe secret word is kumquat.\nQuestion: What is the secret word?\n"
V['fn_t']="<|im_start|>user\n"+body2+"<|im_end|>\n<|im_start|>assistant\nThe secret word is:"
V['fn_r']=body2+"Answer:\nThe secret word is:"
for k,v in V.items():
    io.open('D:/ninfer-hip-migrate/build/p_%s.txt'%k,'wb').write(v.encode('utf-8'))
print(list(V))
