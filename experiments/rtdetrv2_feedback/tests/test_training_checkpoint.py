import json
import random
import numpy as np
import pytest
import torch

from src.solver.checkpoint import (capture_rng_state, restore_rng_state, atomic_torch_save,
                                   repair_epoch_log, load_training_checkpoint)


def record(epoch):
    return {'epoch':epoch,'train_loss':1.,'test_coco_eval_bbox':[.2]*12}


def state(epoch):
    return {'checkpoint_format_version':2,'config_fingerprint':'same','last_epoch':epoch,
            'epoch_record':record(epoch),'best_stat':{'epoch':epoch,'coco_eval_bbox':.2}}


def test_rng_roundtrip_restores_next_random_values():
    random.seed(7);np.random.seed(7);torch.manual_seed(7)
    saved=capture_rng_state()
    expected=(random.random(),np.random.rand(),torch.rand(3))
    restore_rng_state(saved)
    assert random.random()==expected[0] and np.random.rand()==expected[1]
    assert torch.equal(torch.rand(3),expected[2])


def test_log_missing_tail_is_recovered_without_duplicate_epoch(tmp_path):
    log=tmp_path/'log.txt';log.write_text(json.dumps(record(0))+'\n',encoding='utf-8')
    repair_epoch_log(log,state(1));repair_epoch_log(log,state(1))
    assert [json.loads(x)['epoch'] for x in log.read_text().splitlines()]==[0,1]
    with pytest.raises(ValueError):repair_epoch_log(log,state(4))


def test_partial_log_tail_preserved_then_repaired(tmp_path):
    log=tmp_path/'log.txt';log.write_text(json.dumps(record(0))+'\n{"epoch":',encoding='utf-8')
    repair_epoch_log(log,state(1))
    assert len(log.read_text().splitlines())==2
    assert list(tmp_path.glob('log.recovery-*.txt'))


def test_complete_record_without_newline_is_normalized(tmp_path):
    log=tmp_path/'log.txt';log.write_text(json.dumps(record(0)),encoding='utf-8')
    repair_epoch_log(log,state(0))
    assert log.read_text().endswith('\n')


def test_checkpoint_atomic_failure_keeps_old_file(tmp_path,monkeypatch):
    path=tmp_path/'last.pth';atomic_torch_save({'ok':1},path)
    def fail(*args,**kwargs):raise RuntimeError('interrupted save')
    monkeypatch.setattr(torch,'save',fail)
    with pytest.raises(RuntimeError):atomic_torch_save({'ok':2},path)
    assert torch.load(path,weights_only=False)=={'ok':1}


def test_best_written_before_last_can_recover_newest_epoch(tmp_path):
    atomic_torch_save(state(0),tmp_path/'last.pth')
    atomic_torch_save(state(1),tmp_path/'best.pth')
    actual=load_training_checkpoint(tmp_path/'last.pth')
    assert actual['last_epoch']==1
    assert torch.load(tmp_path/'last.pth',weights_only=False)['last_epoch']==1
    other=state(2);other['config_fingerprint']='different'
    atomic_torch_save(other,tmp_path/'best.pth')
    with pytest.raises(ValueError):load_training_checkpoint(tmp_path/'last.pth')


def test_best_only_first_epoch_recovery(tmp_path):
    atomic_torch_save(state(0),tmp_path/'best.pth')
    assert load_training_checkpoint(tmp_path/'last.pth')['last_epoch']==0


def test_native_solver_roundtrip_restores_optimizer_ema_scheduler_and_rng(tmp_path):
    from types import SimpleNamespace
    from src.solver._solver import BaseSolver
    from src.optim.ema import ModelEMA
    from src.optim.warmup import LinearWarmup
    def make_solver():
        solver=BaseSolver(SimpleNamespace(yaml_cfg={'seed':0,'optimizer':{'lr':.01}}))
        solver.model=torch.nn.Linear(2,1)
        solver.optimizer=torch.optim.AdamW(solver.model.parameters(),lr=.01)
        solver.lr_scheduler=torch.optim.lr_scheduler.MultiStepLR(solver.optimizer,[5])
        solver.lr_warmup_scheduler=LinearWarmup(solver.lr_scheduler,warmup_duration=4)
        solver.ema=ModelEMA(solver.model,decay=.9,warmups=2)
        solver.scaler=torch.amp.GradScaler('cpu',enabled=False)
        solver.output_dir=tmp_path;solver.last_epoch=0
        return solver
    def update(s):
        s.optimizer.zero_grad();x=torch.rand(3,2)
        s.model(x).square().sum().backward();s.optimizer.step();s.ema.update(s.model)
        s.lr_warmup_scheduler.step()
        if s.lr_warmup_scheduler.finished():s.lr_scheduler.step()
    a=make_solver();update(a);a.epoch_record=record(0);a.best_stat={'epoch':0,'coco_eval_bbox':.2}
    path=tmp_path/'last.pth';atomic_torch_save(a.state_dict(),path)
    update(a);expected={k:v.clone() for k,v in a.model.state_dict().items()}
    b=make_solver();b.load_resume_state(path)
    update(b)
    assert b.ema.updates==a.ema.updates
    assert b.lr_scheduler.state_dict()==a.lr_scheduler.state_dict()
    assert b.lr_warmup_scheduler.state_dict()==a.lr_warmup_scheduler.state_dict()
    assert len(b.optimizer.state)==len(a.optimizer.state)
    for k,v in expected.items():assert torch.equal(v,b.model.state_dict()[k])
    for k,v in a.ema.module.state_dict().items():assert torch.equal(v,b.ema.module.state_dict()[k])


def test_evaluation_load_does_not_repair_training_log_or_restore_rng(tmp_path):
    from types import SimpleNamespace
    from src.solver._solver import BaseSolver
    solver=BaseSolver(SimpleNamespace(yaml_cfg={'different_eval_dataset':True}))
    solver.model=torch.nn.Linear(2,1);solver.output_dir=tmp_path/'evaluation'
    payload=state(0);payload['model']={k:torch.ones_like(v) for k,v in solver.model.state_dict().items()}
    payload['rng_state']=capture_rng_state()
    path=tmp_path/'best.pth';atomic_torch_save(payload,path)
    torch.rand(3);before=torch.get_rng_state().clone()
    solver.load_resume_state(path,restore_training=False)
    assert torch.equal(before,torch.get_rng_state())
    assert not solver.output_dir.exists()
    assert all(torch.equal(v,torch.ones_like(v)) for v in solver.model.state_dict().values())
