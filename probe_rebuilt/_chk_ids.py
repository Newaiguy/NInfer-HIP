import os
os.chdir(r'D:\ninfer-hip-migrate')
ids = {}
for n in ['65536','81920','92160','95232','97280','98000','100000']:
    with open(f'ids_{n}.txt') as f:
        ids[n] = [int(x) for x in f.read().split()]
    print(n, len(ids[n]))
def prefix(a, b):
    return ids[a][:len(ids[b])] == ids[b]
print('92160 prefix of 95232:', prefix('95232','92160'))
print('92160 prefix of 97280:', prefix('97280','92160'))
print('95232 prefix of 97280:', prefix('97280','95232'))
print('95232 prefix of 100000:', prefix('100000','95232'))
print('97280 prefix of 100000:', prefix('100000','97280'))