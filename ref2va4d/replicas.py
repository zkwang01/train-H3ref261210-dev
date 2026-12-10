"""Data parallel updates across replicas whose individual models span multiple GPUs."""
import os

import torch
import torch.distributed as dist


def init_replicas():
    """Initialize NCCL on the caller's selected CUDA device, returning rank and size."""
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    if int(os.environ.get("WORLD_SIZE", "1")) == 1:
        return 0, 1
    dist.init_process_group("nccl", init_method="env://")
    return dist.get_rank(), dist.get_world_size()


def partition_steps(order, rank, world_size):
    """Yield one aligned local slot per global step for a shared, shuffled order."""
    if not 0 <= rank < world_size:
        raise ValueError("Invalid replica rank or world size")
    for start in range(0, len(order), world_size):
        count = min(world_size, len(order) - start)
        active = rank < count
        yield order[start + rank if active else start], count, active


@torch.no_grad()
def sync_gradients(params, active_count, active):
    """Average dense gradients across active replicas, preserving globally absent grads.

    Each process passes the same parameter order and calls this before clipping or
    stepping. An inactive replica can skip backward but still joins all collectives.
    Local sharding can differ in CUDA ordinals; one device handles the collectives.
    """
    size = dist.get_world_size() if dist.is_initialized() else 1
    if not 1 <= active_count <= size or (size == 1 and not active):
        raise ValueError("Invalid active replica count")
    if size == 1:
        return
    params = list(params)
    if not params:
        return
    device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else torch.device("cpu")
    local = [active and p.grad is not None for p in params]
    used = torch.tensor(local, dtype=torch.int32, device=device)
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    selected = []
    for param, contributed, present in zip(params, local, used.tolist()):
        if not present:
            param.grad = None
            continue
        if param.grad is None:
            param.grad = torch.empty_like(param, memory_format=torch.contiguous_format)
        elif not param.grad.is_contiguous():
            param.grad = param.grad.contiguous()
        selected.append((param.grad.view(-1), contributed))
    elements = sum(grad.numel() for grad, _ in selected)
    if not elements:
        return

    # Reuse 32 MiB of scratch even when a single parameter exceeds the bucket size.
    buffer = torch.empty(min(elements, 8 * 1024**2), dtype=torch.float32, device=device)
    writes = []
    filled = 0
    for grad, contributed in selected:
        offset = 0
        while offset < grad.numel():
            n = min(buffer.numel() - filled, grad.numel() - offset)
            segment = grad.narrow(0, offset, n)
            slot = buffer.narrow(0, filled, n)
            if contributed:
                slot.copy_(segment)
            else:
                slot.zero_()
            writes.append((segment, slot))
            offset += n
            filled += n
            if filled == buffer.numel() or n == elements:
                dist.all_reduce(buffer[:filled])
                buffer[:filled].div_(active_count)
                for target, value in writes:
                    target.copy_(value)
                writes.clear()
                filled = 0
            elements -= n
