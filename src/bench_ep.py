"""python src/bench_ep.py model.onnx  -> latency per execution provider"""
import sys,time,numpy as np,onnxruntime as ort
ort.set_default_logger_severity(3)
f=sys.argv[1]
def run(n,pv):
    try:
        a=time.time(); s=ort.InferenceSession(f,providers=pv); i=s.get_inputs()[0]
        x={i.name:np.random.rand(*[d if isinstance(d,int) else 1 for d in i.shape]).astype('f')}; r=s.run(None,x); L=time.time()-a; t=[]
        for _ in range(15): b=time.time(); s.run(None,x); t.append(time.time()-b)
        print(f'{n:18s} load {L:5.1f}s {np.median(t)*1e3:6.0f} ms',i.shape,[(o.name,q.shape) for o,q in zip(s.get_outputs(),r)],flush=True)
    except Exception as e: print(n,'FAILED',str(e)[:150],flush=True)
run('cpu',['CPUExecutionProvider'])
for u in sys.argv[2:]: run('coreml '+u,[('CoreMLExecutionProvider',{'ModelFormat':'MLProgram','MLComputeUnits':u}),'CPUExecutionProvider'])
