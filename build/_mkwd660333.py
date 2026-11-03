
import io
F=["The garden was quiet in the early morning light.","She wrote the letter slowly and sealed it with wax.","The old bridge crosses the river near the mill.","Rain fell on the roof for most of the afternoon."]
for w in ['kumquat','pineapple','zephyr','tangerine']:
    body="\n".join(F)+"\nThe secret word is "+w+".\nQuestion: What is the secret word?\n"
    io.open('D:/ninfer-hip-migrate/build/p_sw_%s.txt'%w,'wb').write(("<|im_start|>user\n"+body+"<|im_end|>\n<|im_start|>assistant\nThe secret word is").encode('utf-8'))
print('ok')
