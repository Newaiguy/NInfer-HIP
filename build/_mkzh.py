
data = "###ID zh\n请用三句话解释什么是注意力机制，并说明它为什么能处理长上下文。\n###END\n"
open(r"D:\ninfer-hip-migrate\tasks_zh_small.txt","wb").write(data.encode("utf-8"))
print("ok")
