import hashlib
import json
import math
import os
from pathlib import Path
import random
import uuid

import numpy as np
import torch


def capture_rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),
            'torch_cpu':torch.get_rng_state(),
            'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'].cpu())
    if state.get('torch_cuda') is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['torch_cuda']])


def config_fingerprint(cfg):
    data=dict(getattr(cfg,'yaml_cfg',{}))
    for key in ('resume','tuning','last_epoch','config','test_only','print_rank','print_method'):
        data.pop(key,None)
    return hashlib.sha256(json.dumps(data,sort_keys=True,default=str).encode('utf-8')).hexdigest()


def atomic_torch_save(state, path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        with temp.open('wb') as handle:
            torch.save(state,handle);handle.flush();os.fsync(handle.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()


def _record_valid(record, epoch):
    if not isinstance(record,dict) or type(record.get('epoch')) is not int or record['epoch']!=epoch:
        raise ValueError('Epoch records must be contiguous from zero')
    metric=record.get('test_coco_eval_bbox')
    if not isinstance(metric,list) or len(metric)!=12 or not all(math.isfinite(float(x)) for x in metric):
        raise ValueError('Epoch record lacks finite validation bbox metrics')


def repair_epoch_log(path, state):
    """Recover the only possible missing tail from a post-validation checkpoint.

    Preserve a torn original before atomic rewrite. Never invent older missing
    validation epochs or discard a valid record beyond available model state.
    """
    if state.get('checkpoint_format_version')!=2:
        return
    path=Path(path);epoch=state['last_epoch'];record=state['epoch_record']
    _record_valid(record,epoch)
    text=path.read_text(encoding='utf-8') if path.exists() else ''
    lines=text.splitlines();records=[];partial=False
    for i,line in enumerate(lines):
        if not line.strip():continue
        try:item=json.loads(line)
        except json.JSONDecodeError:
            if i!=len(lines)-1:raise ValueError('Corrupt non-tail epoch log')
            partial=True;break
        _record_valid(item,len(records));records.append(item)
    if len(records)<epoch or len(records)>epoch+1:
        raise ValueError('Checkpoint and validation log have an unrecoverable epoch gap')
    if len(records)==epoch+1:
        if records[-1]!=record:raise ValueError('Last logged epoch differs from checkpoint record')
        if not partial and (not text or text.endswith('\n')):return
    else:
        records.append(record)
    path.parent.mkdir(parents=True,exist_ok=True)
    if partial:
        path.with_name('log.recovery-'+uuid.uuid4().hex+'.txt').write_text(text,encoding='utf-8')
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        with temp.open('w',encoding='utf-8') as handle:
            for item in records:handle.write(json.dumps(item,allow_nan=False)+'\n')
            handle.flush();os.fsync(handle.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()


def load_training_checkpoint(path):
    """Load trusted local training state and repair an interrupted best/last pair."""
    path=Path(path)
    state=torch.load(path,map_location='cpu',weights_only=False) if path.exists() else None
    if path.name!='last.pth':
        if state is None:raise FileNotFoundError(path)
        return state
    best_path=path.with_name('best.pth')
    best=torch.load(best_path,map_location='cpu',weights_only=False) if best_path.exists() else None
    if state is None:
        if best is None or best.get('checkpoint_format_version')!=2 or best.get('last_epoch')!=0:
            raise ValueError('Missing last checkpoint; only first-epoch atomic best recovery is safe')
        atomic_torch_save(best,path);return best
    if best is not None and best.get('last_epoch',-1)>state.get('last_epoch',-1):
        if (state.get('checkpoint_format_version')!=2 or best.get('checkpoint_format_version')!=2
                or best.get('config_fingerprint')!=state.get('config_fingerprint')
                or best['last_epoch']!=state['last_epoch']+1):
            raise ValueError('Newer best checkpoint does not belong to the same recoverable run')
        atomic_torch_save(best,path);return best
    return state
