
import io
codes=["7391","48213","4821","8213","12345","98765","22222","31415"]
for i,c in enumerate(codes):
    t=io.open('D:/ninfer-hip-migrate/build/_N%d.txt'%i,'rb').read().decode('utf-8','replace')
    print(c,'->',repr(t[:120]))
