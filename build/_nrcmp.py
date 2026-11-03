import sys
def dbg(p):
    out=[]
    for line in open(p,encoding='utf-8',errors='replace'):
        if line.startswith('[dbg] '):
            out.append(line.rstrip())
    return out
a=dbg(r'D:/ninfer-hip-migrate/build/_nr_a.txt'); b=dbg(r'D:/ninfer-hip-migrate/build/_nr_b.txt')
print('lines',len(a),len(b))
for i in range(min(len(a),len(b))):
    if a[i]!=b[i]:
        print('FIRST DIFF at dbg line',i)
        for j in range(max(0,i-6),min(len(a),i+4)):
            mark='>>' if j==i else '  '
            print(mark,a[j])
            if a[j]!=b[j]: print('   B:',b[j])
        break
else:
    print('all dbg lines identical')
