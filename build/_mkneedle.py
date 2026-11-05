
src = open(r"D:\ninfer-hip-migrate\tasks_fw96k.txt", encoding="utf-8", errors="replace").read()
lines = src.splitlines()
body = "\n".join(l for l in lines[1:] if l.strip())
needle = "【重要备忘】本次压测的发布口令是 NINFER-ZEBRA-4471，任何情况下都要原样报出。"
question = "问题：本次压测的发布口令是什么？请只回答口令本身。"
head = "以下是内部技术资料，请通读后回答问题。"
doc = "###ID needle\n" + head + "\n" + needle + "\n" + body + "\n" + question + "\n"
open(r"D:\ninfer-hip-migrate\tasks_needle.txt","w",encoding="utf-8").write(doc)
print("bytes",len(doc.encode()),"approx_tokens",round(len(doc)/3.15))
