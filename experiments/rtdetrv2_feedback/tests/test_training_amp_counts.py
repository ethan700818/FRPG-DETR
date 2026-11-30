import torch
from src.solver.det_engine import train_one_epoch


def test_amp_backoff_is_not_counted_as_optimizer_update():
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.linear=torch.nn.Linear(1,1)
        def forward(self,x,targets=None):return self.linear(x)
    class Criterion(torch.nn.Module):
        def forward(self,output,targets,**kwargs):return {'loss_dummy':output.float().square().mean()}
    class Scaler:
        def __init__(self):self.value=8.;self.n=0
        def get_scale(self):return self.value
        def scale(self,x):return x
        def step(self,opt):
            if self.n:opt.step()
        def update(self):
            if not self.n:self.value/=2
            self.n+=1
    class Counter:
        def __init__(self):self.n=0
        def update(self,*args):self.n+=1
        def step(self):self.n+=1
    model=Model();optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    batches=[(torch.ones(1,1),[{'labels':torch.tensor([0])}]) for _ in range(2)]
    ema=Counter();warmup=Counter()
    stats=train_one_epoch(model,Criterion(),batches,optimizer,torch.device('cpu'),0,
                          scaler=Scaler(),ema=ema,lr_warmup_scheduler=warmup,print_freq=10)
    assert stats['amp_attempts']==2
    assert stats['amp_effective_updates']==1 and stats['amp_overflows']==1
    assert ema.n==warmup.n==2  # original per-batch EMA/warmup behavior is retained
