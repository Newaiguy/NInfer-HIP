import random
random.seed(7)
pool=[
 'The quarterly planning meeting was moved to Thursday afternoon.',
 'Our team reviewed the deployment checklist before the release.',
 'The library opens at nine and closes at six on weekdays.',
 'She wrote a short note about the upcoming training session.',
 'The backup job runs every night and reports its status by email.',
 'He prefers to keep the documentation close to the source files.',
 'The weather forecast suggests light rain in the early morning.',
 'A small group gathered near the entrance to discuss the schedule.',
 'The revised budget was approved without further discussion.',
 'They printed two copies of the report for the record.',
]
lines=[]
for i in range(1900):
    lines.append(random.choice(pool))
needle_at=len(lines)//2
lines.insert(needle_at,'Remember this code: 7F3K9Q.')
body=chr(10).join(lines)
body+=chr(10)+'Question: What is the code? Answer with one word.'+chr(10)+'Answer:'
out='###ID cp32k'+chr(10)+body+chr(10)
open('D:/ninfer-hip-migrate/tasks_cp32k.txt','w',encoding='utf-8',newline=chr(10)).write(out)
print('bytes',len(out),'lines',len(lines),'needle_line',needle_at)