# -*- coding: utf-8 -*-
import os
base = open(r'D:\ninfer-hip-migrate\tasks_ascii122k.txt','rb').read().decode('utf-8')
lines = base.split('\n')
body = '\n'.join(lines[1:]).rstrip()
tail = ("\n\nThe following section continues the discussion in continuous prose rather than"
        " bullet points, so that the narrative flow is preserved.\n\n")
out = '###ID prose128k\n' + body + tail
p = r'D:\ninfer-hip-migrate\tasks_prose128k.txt'
open(p,'wb').write(out.encode('utf-8'))
print('chars', len(out))
