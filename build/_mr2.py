
d=open('D:/ninfer-hip-migrate/build/_mtroute.txt',encoding='utf-8',errors='replace').read()
lines=[l.strip() for l in d.splitlines() if '[mt-route]' in l]
w2=[l for l in lines if 'width=2 ' in l]
w34=[l for l in lines if 'width=3 ' in l or 'width=4 ' in l]
print('total', len(lines), 'w2', len(w2), 'w34', len(w34))
print('--- verify-ish (first 3) ---')
for l in w34[:3]: print(l)
print('--- mtp (first 4) ---')
for l in w2[:4]: print(l)
