import random, os
random.seed(11)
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
sizes={'1k':60,'4k':240,'8k':480,'16k':950,'23k':1400}
for tag,n in sizes.items():
    for place in ['m','e']:
        lines=[random.choice(pool) for _ in range(n)]
        if place=='m': idx=n//2
        else: idx=n-1
        lines.insert(idx,'Remember this code: 7F3K9Q.')
        body=chr(10).join(lines)+chr(10)+'Question: What is the code? Answer with one word.'+chr(10)+'Answer:'
        out='###ID cp'+tag+place+chr(10)+body+chr(10)
        p='D:/ninfer-hip-migrate/tasks_cp'+tag+place+'.txt'
        open(p,'w',encoding='utf-8',newline=chr(10)).write(out)
        print(p,len(out))