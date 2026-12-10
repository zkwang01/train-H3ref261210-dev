"""Rolling checkpoint for trainable Ref2VA parameters and AdamW state."""
import json
import os
import tempfile
from pathlib import Path

import torch


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(v) for v in value)
    return value


def _layout(pipe, optimizer):
    params = {k: p for k, p in pipe.dit.named_parameters() if p.requires_grad}
    names = {id(p): k for k, p in params.items()}
    groups = [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    return params, groups


def _identity(identity):
    return json.dumps(identity, default=os.fspath, sort_keys=True, allow_nan=False)


def save_train_state(path, pipe, optimizer, step, identity):
    """Atomically publish a CPU checkpoint after a completed optimizer update."""
    if type(step) is not int or step < 0:
        raise ValueError("step must be a non-negative integer")
    path = Path(path)
    params, groups = _layout(pipe, optimizer)
    payload = dict(format=1, step=step, identity=_identity(identity), parameters=_cpu(params),
                   optimizer=_cpu(optimizer.state_dict()), group_names=groups)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temp = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def restore_train_state(path, pipe, optimizer, identity):
    """Restore into the already-constructed model and optimizer. Return completed steps."""
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["format"] != 1 or saved["identity"] != _identity(identity):
        raise ValueError("Training checkpoint format or run identity does not match")
    if type(saved["step"]) is not int or saved["step"] < 0:
        raise ValueError("Invalid training checkpoint step")
    params, groups = _layout(pipe, optimizer)
    if params.keys() != saved["parameters"].keys() or groups != saved["group_names"]:
        raise ValueError("Training checkpoint parameter names or optimizer group order differ")
    for name, param in params.items():
        value = saved["parameters"][name]
        if value.shape != param.shape or value.dtype != param.dtype:
            raise ValueError(f"Training checkpoint shape or dtype mismatch for {name}")
    optimizer.load_state_dict(saved["optimizer"])
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(saved["parameters"][name])
    return saved["step"]
