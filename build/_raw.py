import sys
d = open(sys.argv[1], "rb").read().decode("utf-8", "replace")
print("---BEGIN---")
print(d)
print("---END---")