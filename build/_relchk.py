import json
d=json.load(open(r'D:\ninfer-hip-migrate\build\_rel4.out',encoding='utf-8'))
print({k:d.get(k) for k in ('id','tag_name','message','errors','html_url')})