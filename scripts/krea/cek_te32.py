"""Uji engines/mage/te32.h (text encoder Krea 2 fp32 di CPU) terhadap mlx-lm fp32, dengan model kecil acak. Tanpa GPU.

    python scripts/krea/cek_te32.py        (butuh mlx, mlx-lm, numpy, clang++)

Bobot campuran 4-bit, 8-bit dan bf16, didekuantisasi lalu dibulatkan ke bf16 seperti acuan Krea. Ambang: galat relatif
per lapis <= 1e-5.
"""
import json
import os
import struct
import subprocess
import tempfile

import mlx.core as mx
import numpy as np
from mlx_lm.models import qwen3

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CPP = r'''
#include TE
#include <fstream>
#include <sstream>
#include <map>
#include <chrono>
int main(int,char**v){ std::ifstream b(v[1],std::ios::binary); std::string d((std::istreambuf_iterator<char>(b)),{}); std::map<std::string,te32::Tensor> m; std::ifstream ix(v[2]); std::string ln;
 te32::Cfg g; std::vector<int32_t> ids; std::vector<int> sel; int drop=0;
 while(std::getline(ix,ln)){std::istringstream s(ln);std::string k;s>>k; if(k=="cfg"){s>>g.D>>g.Hq>>g.Hk>>g.hd>>g.F>>g.nl>>g.eps>>g.theta;} else if(k=="ids"){int i;while(s>>i)ids.push_back(i);} else if(k=="sel"){s>>drop;int i;while(s>>i)sel.push_back(i);} else {te32::Tensor t;size_t o;s>>t.dtype>>o;int i;while(s>>i)t.shape.push_back(i);t.p=d.data()+o;m[k]=t;}}
 std::vector<float> o; auto t0=std::chrono::steady_clock::now(); auto e=te32::encode([&](const std::string&n){auto i=m.find(n);return i==m.end()?te32::Tensor{}:i->second;},g,ids,sel,drop,o); fprintf(stderr,"%s %.2f s\n",e.empty()?"ok":e.c_str(),std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()); std::ofstream(v[3],std::ios::binary).write((char*)o.data(),o.size()*4); return !e.empty(); }
'''
os.chdir(tempfile.mkdtemp(prefix="te32_"))
open("te.cpp", "w").write(CPP)
D,Hq,Hk,hd,F,nl,V=256,4,2,128,512,6,300
r=np.random.default_rng(1); t={}
def put(n,a,bits):
    w=mx.array(a.astype(np.float32))
    if bits: q,s,b=mx.quantize(w,64,bits); t[n+'.weight'],t[n+'.scales'],t[n+'.biases']=q,s.astype(mx.bfloat16),b.astype(mx.bfloat16)
    else: t[n+'.weight']=w.astype(mx.bfloat16)
P='language_model.'
put(P+'embed_tokens',r.normal(0,.05,(V,D)),8)
for l in range(nl):
    p=P+f'layers.{l}.'
    for i,(n,a,b) in enumerate((('self_attn.q_proj',Hq*hd,D),('self_attn.k_proj',Hk*hd,D),('self_attn.v_proj',Hk*hd,D),('self_attn.o_proj',D,Hq*hd),('mlp.gate_proj',F,D),('mlp.up_proj',F,D),('mlp.down_proj',D,F))): put(p+n,r.normal(0,.06,(a,b)),[4,8,0][(i+l)%3])
    for n,k in (('input_layernorm',D),('post_attention_layernorm',D),('self_attn.q_norm',hd),('self_attn.k_norm',hd)): put(p+n,1+r.normal(0,.1,k),0)
mx.save_safetensors('te.safetensors',t)
raw=open('te.safetensors','rb').read(); n=struct.unpack('<Q',raw[:8])[0]; h=json.loads(raw[8:8+n]); ids=[int(x) for x in r.integers(0,V,40)]; sel,drop=[0,2,5],7
with open('te.idx','w') as f:
    f.write(f'cfg {D} {Hq} {Hk} {hd} {F} {nl} 1e-6 5000000\nids {" ".join(map(str,ids))}\nsel {drop} {" ".join(map(str,sel))}\n')
    for k,v in h.items():
        if k!='__metadata__': f.write(f"{k} {v['dtype']} {8+n+v['data_offsets'][0]} {' '.join(map(str,v['shape']))}\n")
# acuan: mlx-lm qwen3 fp32 dengan bobot didekuantisasi lalu dibulatkan ke bf16 (seperti muat_mlx acuan Krea)
W={}
for k in t:
    if k.endswith('.weight'):
        b=k[:-7]; w=t[k]
        if b+'.scales' in t:
            s,bi=t[b+'.scales'],t[b+'.biases']; bits=w.shape[1]*32//(s.shape[1]*64)
            w=mx.dequantize(w,s.astype(mx.float32),bi.astype(mx.float32),64,bits)
        W[k[len(P):]]=w.astype(mx.bfloat16).astype(mx.float32)
a=qwen3.ModelArgs(model_type='qwen3',hidden_size=D,num_hidden_layers=nl,intermediate_size=F,num_attention_heads=Hq,rms_norm_eps=1e-6,vocab_size=V,num_key_value_heads=Hk,max_position_embeddings=4096,rope_theta=5e6,head_dim=hd,tie_word_embeddings=True)
m=qwen3.Qwen3Model(a); m.load_weights([(k,v) for k,v in W.items()]+[('norm.weight',mx.ones(D))],strict=True)
x=m.embed_tokens(mx.array([ids])); hs=[x]
for L in m.layers: x=L(x,'causal',None); hs.append(x)
ref=np.stack([np.array(hs[i])[0,drop:] for i in sel],1).astype(np.float64)
subprocess.run(["clang++", "-std=c++17", "-O2", "-DTE=\"%s/engines/mage/te32.h\"" % ROOT, "te.cpp", "-o", "te", "-lpthread"]
               + (["-framework", "Accelerate"] if os.uname().sysname == "Darwin" else []), check=True)
subprocess.run(["./te", "te.safetensors", "te.idx", "te.out"], check=True)
o = np.fromfile("te.out", "<f4").reshape(ref.shape).astype(np.float64)
g = [float(np.linalg.norm(o[:, j] - ref[:, j]) / np.linalg.norm(ref[:, j])) for j in range(len(sel))]
print("galat relatif per lapis:", ["%.2e" % x for x in g], "->", "LULUS" if max(g) <= 1e-5 else "GAGAL")
raise SystemExit(max(g) > 1e-5)
