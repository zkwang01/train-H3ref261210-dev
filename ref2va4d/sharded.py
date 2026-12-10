"""Single-scene-per-rank FSDP2 training and portable Ref2VA adapter checkpoints."""
import json
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from .train_state import _identity, _layout


def shard_dit(dit, mesh=None):
    """Shard the initialized backbone and adapters before constructing AdamW."""
    if mesh is None:
        mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    # Keep FP32 trainable parameters and the original BF16 frozen weights.
    policy = MixedPrecisionPolicy(reduce_dtype=torch.float32, cast_forward_inputs=False)
    for module in [*dit.blocks, dit]:
        fully_shard(module, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    return dit


@torch.no_grad()
def clip_sharded_grad_norm_(params, max_norm):
    """Clip the global L2 norm after FSDP has averaged and sharded gradients."""
    grads = [p.grad.to_local() for p in params if p.grad is not None]
    device = (torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl"
              else torch.device("cpu"))
    squared = torch.zeros((), device=device, dtype=torch.float32)
    if grads:
        norms = torch.stack(torch._foreach_norm(grads, 2.0))
        squared = norms.float().square().sum()
    dist.all_reduce(squared)
    norm = squared.sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite sharded gradient norm")
    if grads:
        torch._foreach_mul_(grads, (max_norm / (norm + 1e-6)).clamp(max=1))
    return norm


def _cpu_on_writer(tensor):
    if isinstance(tensor, DTensor):
        tensor = tensor.detach().full_tensor()
    if dist.get_rank() == 0:
        return tensor.detach().cpu().contiguous()
    return None


def _write_once(path, writer):
    path = Path(path)
    error = [None]
    if dist.get_rank() == 0:
        temp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
                temp = Path(stream.name)
            writer(temp)
            with temp.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temp, path)
        except Exception as exc:
            error[0] = f"{type(exc).__name__}: {exc}"
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise OSError(f"Could not write {path}: {error[0]}")


def _shard_slice(template):
    shape, offsets = compute_local_shape_and_global_offset(template.shape, template.device_mesh, template.placements)
    return tuple(slice(start, start + size) for start, size in zip(offsets, shape))


def save_sharded_adapter(pipe, path, options):
    from .training import adapter_metadata
    tensors = {k: _cpu_on_writer(p) for k, p in pipe.dit.named_parameters() if p.requires_grad}
    _write_once(path, lambda temp: save_file(tensors, str(temp), metadata=adapter_metadata(pipe, options)))


@torch.no_grad()
def load_sharded_adapter(pipe, path):
    """Load into an already attached and sharded adapter, returning its options."""
    params = {k: p for k, p in pipe.dit.named_parameters() if p.requires_grad}
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        options = json.loads(reader.metadata()["ref2va4d_v1"])
        saved_geometry = dict(camera_encoding=options.get("camera_encoding", "viewnext"),
                              rice_dense_registers=options.get("rice_dense_registers", False))
        if saved_geometry != pipe.ref2va4d_geometry_options:
            raise ValueError("Adapter camera encoding or register layout does not match the sharded model")
        if set(reader.keys()) != params.keys():
            raise ValueError("Adapter parameter names do not match")
        for name, p in params.items():
            source = reader.get_slice(name)
            if tuple(source.get_shape()) != tuple(p.shape):
                raise ValueError(f"Adapter shape mismatch for {name}")
            p.to_local().copy_(source[_shard_slice(p)])
        pipe.ref2va4d_reference_conditioning = reader.metadata().get("ref2va4d_reference_conditioning")
        pipe.ref2va4d_fixed_prompt = json.loads(reader.metadata().get("ref2va4d_fixed_prompt", "null"))
    return options


def save_sharded_train_state(path, pipe, optimizer, step, identity):
    """Collectively publish the same format-1 checkpoint used by the BF16 trainer."""
    if type(step) is not int or step < 0:
        raise ValueError("Invalid optimizer step")
    params, groups = _layout(pipe, optimizer)
    values = {name: _cpu_on_writer(p) for name, p in params.items()}
    state = optimizer.state_dict()
    for index, moments in list(state["state"].items()):
        state["state"][index] = {k: _cpu_on_writer(v) if isinstance(v, torch.Tensor) else v
                                 for k, v in moments.items()}
    payload = dict(format=1, step=step, identity=_identity(identity), parameters=values,
                   optimizer=state, group_names=groups)
    _write_once(path, lambda temp: torch.save(payload, temp))


@torch.no_grad()
def restore_sharded_train_state(path, pipe, optimizer, identity):
    """Restore both adapter and AdamW from a portable checkpoint via local mmap slices."""
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["format"] != 1 or saved["identity"] != _identity(identity):
        raise ValueError("Training checkpoint format or run identity does not match")
    if type(saved["step"]) is not int or saved["step"] < 0:
        raise ValueError("Invalid training checkpoint step")
    params, groups = _layout(pipe, optimizer)
    if params.keys() != saved["parameters"].keys() or groups != saved["group_names"]:
        raise ValueError("Training checkpoint parameter names or optimizer group order differ")
    state = saved["optimizer"]
    for names, group in zip(groups, state["param_groups"], strict=True):
        for name, index in zip(names, group["params"], strict=True):
            p = params[name]
            value = saved["parameters"][name]
            if value.shape != p.shape or value.dtype != p.dtype:
                raise ValueError(f"Checkpoint parameter shape or dtype differs for {name}")
            slices = _shard_slice(p)
            local = p.to_local()
            local.copy_(value[slices])
            for key, moment in state["state"].get(index, {}).items():
                if key == "step":
                    continue
                if moment.shape != p.shape or moment.dtype != p.dtype:
                    raise ValueError(f"AdamW state {name}.{key} does not match parameter")
                shard = moment[slices].to(local.device).contiguous()
                state["state"][index][key] = DTensor.from_local(
                    shard, p.device_mesh, p.placements, shape=p.shape, stride=p.stride(), run_check=False)
    optimizer.load_state_dict(state)
    return saved["step"]
