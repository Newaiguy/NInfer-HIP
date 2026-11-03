
import io
pool=[
"The morning sun warmed the quiet garden as birds began to sing.",
"She poured a cup of tea and watched the rain fall on the window.",
"The old library smelled of paper and dust, and nobody spoke inside.",
"They walked along the river, talking about nothing in particular.",
"The train arrived late, so we waited on the platform for an hour.",
"A cat slept on the warm stone wall beside the wooden gate.",
"The market was full of vegetables, fruit, and the smell of fresh bread.",
"He repaired the bicycle carefully and then tested the brakes.",
"The children built a small hut out of branches near the stream.",
"Snow covered the fields and the road was silent all afternoon.",
"The kitchen smelled of onions and garlic while the soup simmered.",
"Every evening the fisherman returned with a small catch and a story.",
"The village festival lasted three days and everyone brought food.",
"She wrote letters to her friend every week without fail.",
"The mountain path was steep but the view from the top was clear.",
"At dusk the lamps along the street were switched on one by one.",
"The bakery opens early and closes when the bread is gone.",
"Rain drummed on the roof while the family played cards inside.",
"He kept the old photographs in a box under the bed.",
"The bus stopped at every village along the narrow coastal road.",
]
def build(after, path):
    # sentences ~ 12 tokens each; 'after' = number of filler sentences after the needle
    total=60
    before=total-after
    lines=[pool[i%len(pool)] for i in range(before)]
    lines.append("Important note: the meeting will be held in Hangzhou next Tuesday.")
    lines+= [pool[(before+1+i)%len(pool)] for i in range(after)]
    q="Where will the meeting be held? Answer with one word."
    out=['###ID dist%d'%after,'']+lines+['',q,'']
    io.open(path,'wb').write(('\n'.join(out)).encode('utf-8'))
for after in (0,5,15,30,45):
    build(after,'D:/ninfer-hip-migrate/tasks_d%d.txt'%after)
print('ok')
