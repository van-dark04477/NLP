"""GPU telemetry, resumable training & benchmarks share the update engine."""
from net import *
import ctypes as C, threading, gc
class Mem(C.Structure):
    _fields_=[(k,C.c_ulonglong) for k in ('total','free','used')]
class Util(C.Structure):
    _fields_=[(k,C.c_uint) for k in ('gpu','memory')]
class Monitor:
    def __init__(self):
        lib=self.lib=C.WinDLL('nvml.dll')
        dev=self.dev=C.c_void_p()
        assert lib.nvmlInit_v2()==0 and lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(dev))==0
        self.stop=threading.Event()
        self.peak=0
        self.rows=[]
        self.poll()
        self.thread=threading.Thread(target=self.track,daemon=True)
        self.thread.start()
    def poll(self):
        m,u=Mem(),Util()
        assert self.lib.nvmlDeviceGetMemoryInfo(self.dev,C.byref(m))==0
        assert self.lib.nvmlDeviceGetUtilizationRates(self.dev,C.byref(u))==0
        self.peak=max(self.peak,m.used)
        self.rows.append([time.time(),m.used/2**20,int(u.gpu)])
    def track(self):
        while not self.stop.wait(.04):self.poll()
    def guard(self):
        if self.peak>6500000000:raise MemoryError(f'NVML peak {self.peak}')
    def done(self):
        self.poll()
        self.stop.set()
        self.thread.join()
        return dict(peak_GB=self.peak/1e9,allocated_GB=torch.cuda.max_memory_allocated()/1e9,
                    reserved_GB=torch.cuda.max_memory_reserved()/1e9,util=float(np.mean([r[2] for r in self.rows])),samples=len(self.rows))
def clean():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
def sync():
    torch.cuda.synchronize()
    return time.perf_counter()
def start_stream():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    torch.cuda.set_stream(stream)
    return stream
class Runner:
    def __init__(self,model,micro=64,batch=64,graphs=True):
        self.m=model.train()
        self.micro=micro
        self.n=batch//micro
        assert self.n*micro==batch
        self.graphs=graphs
        self.pool={}
        self.lr=to(.0003)
        self.opt=torch.optim.AdamW(model.parameters(),lr=self.lr,fused=True,capturable=True,betas=(.9,.98),weight_decay=.01)
    def update(self,j,pad):
        self.opt.zero_grad(set_to_none=True)
        tot=0
        for _ in range(self.n):
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                l=self.m.trainloss(self.micro,j,pad)/self.n
            l.backward()
            tot=tot+l.detach()
        grad=torch.nn.utils.clip_grad_norm_(self.m.parameters(),1.,foreach=True)
        self.opt.step()
        return torch.stack((tot,grad))
    def init(self,j=8,pad=None):
        # Create fused optimizer state without changing the initialization.
        self.lr.fill_(0.)
        for _ in range(3):self.update(j,pad)
        for state in self.opt.state.values():
            for v in state.values():
                if torch.is_tensor(v):v.zero_()
        self.lr.fill_(.0003)
        sync()
    def step(self,j=8,pad=None):
        if not self.graphs:return self.update(j,pad)
        if (j,pad) not in self.pool:
            stream=torch.cuda.current_stream()
            g=torch.cuda.CUDAGraph()
            self.opt.zero_grad(set_to_none=True)
            with torch.cuda.graph(g,stream=stream):
                stats=self.update(j,pad)
            self.pool[j,pad]=g,stats
        g,stats=self.pool[j,pad]
        g.replay()
        return stats
def atomicpt(f,x):
    path=Path(f)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    torch.save(x,tmp)
    os.replace(tmp,path)
