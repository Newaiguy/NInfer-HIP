import sys,difflib
a=open(sys.argv[1],encoding='utf-8',errors='replace').read().splitlines()
b=open(sys.argv[2],encoding='utf-8',errors='replace').read().splitlines()
for l in difflib.unified_diff(a,b,sys.argv[1],sys.argv[2],lineterm=''):
    print(l)
