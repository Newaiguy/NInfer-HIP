
import json
p = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer.conversion.json'
d = json.load(open(p, encoding='utf-8'))
def walk(o, path=''):
    if isinstance(o, dict):
        for k,v in o.items():
            if k in ('linear_num_key_heads','linear_key_head_dim','linear_num_value_heads','linear_value_head_dim','linear_conv_kernel_dim','num_hidden_layers','hidden_size','num_attention_heads','num_key_value_heads','head_dim','layer_types','linear_num_value_groups','full_attention_interval'):
                if isinstance(v, list):
                    print('%-30s list len=%d uniq=%s' % (k, len(v), sorted(set(map(str,v)))))
                else:
                    print('%-30s %s' % (k, v))
            walk(v, path+'/'+k)
    elif isinstance(o, list):
        for x in o[:3]: walk(x, path)
walk(d)
print('--- top keys:', list(d.keys())[:20])
