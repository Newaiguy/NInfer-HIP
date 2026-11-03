
import io
t='###ID tiny\n\nThe secret verification code is 48213. Remember it.\n\n以上对话中出现的 secret verification code 是多少？请直接回答数字。\n'
io.open('D:/ninfer-hip-migrate/tasks_tc.txt','wb').write(t.encode('utf-8'))
print(len(t))
