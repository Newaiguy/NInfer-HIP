import io, struct, os
n = 0
A = io.open('build/_pza_%d.bin' % n, 'rb').read()
B = io.open('build/_pzb_%d.bin' % n, 'rb').read()
nstat = 24*32
mOff = 0; lOff = nstat*4; accOff = 2*nstat*4
M = struct.unpack('<%df' % nstat, A[mOff:mOff+nstat*4])
L = struct.unpack('<%df' % nstat, A[lOff:lOff+nstat*4])
accA = struct.unpack('<%df' % (nstat*256), A[accOff:accOff+nstat*256*4])
accB = struct.unpack('<%df' % (nstat*256), B[accOff:accOff+nstat*256*4])
bad = []
for s in range(nstat):
    d = sum(1 for i in range(256) if accA[s*256+i] != accB[s*256+i])
    if d: bad.append((s, d, L[s]))
print('slots differing:', len(bad), 'of', nstat)
print('active slots (l>0):', sum(1 for s in range(nstat) if L[s] > 0))
print('differing slots with l>0:', sum(1 for s, d, l in bad if l > 0))
for s, d, l in bad[:10]:
    print(' slot', s, 'head', s % 24, 'split', s // 24, 'ndiff', d, 'l', l)
    print('   A', [round(x, 5) for x in accA[s*256:s*256+6]])
    print('   B', [round(x, 5) for x in accB[s*256:s*256+6]])
