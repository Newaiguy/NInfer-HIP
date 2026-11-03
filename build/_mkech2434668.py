
import io
filler=[
"The garden was quiet in the early morning light.",
"She wrote the letter slowly and sealed it with wax.",
"The old bridge crosses the river near the mill.",
"Rain fell on the roof for most of the afternoon.",
"Two cats slept on the warm stones by the door.",
"The train arrived ten minutes behind schedule.",
"He counted the coins twice before putting them away.",
"A small boat drifted past the far bank.",
"The bakery on the corner opens before sunrise.",
"Nobody remembered to close the upstairs window.",
"The path through the forest was covered in leaves.",
"Fresh bread and cheese were laid out on the table.",
]
needle="The secret word is kumquat. Repeat the secret word exactly."
q="Repeat the secret word exactly."
for n in (1,2,3,4,5,6,7,8,9,10,11):
    body=[filler[i%len(filler)] for i in range(n)]+[needle,q]
    txt="<|im_start|>user\n"+ "\n".join(body) +"\n<|im_end|>\n<|im_start|>assistant\n"
    io.open('D:/ninfer-hip-migrate/build/p_ech2_%d.txt'%n,'wb').write(txt.encode('utf-8'))
print('ok')
