"""Keep ZeRO's checkpoint format while avoiding Python per-byte conversion.

PyTorch 2.13's private ZeRO transport builds ByteTensor(bytearray(payload)).
Use a CPU buffer view for that transport only. The optimizer's partitioning,
collectives, tensor placement and consolidated state_dict remain unchanged.
"""
import io
import threading

import torch
import torch.distributed as dist


_transport_lock = threading.RLock()


def _buffer_broadcast_object(obj, src_rank, group=dist.group.WORLD, device=torch.device("cpu")):
    if dist.get_rank() == src_rank:
        buffer = io.BytesIO()
        torch.save(obj, buffer)
        # frombuffer retains its CPU buffer owner. The blocking device copy and
        # broadcasts complete before this function releases the serialization.
        payload = torch.frombuffer(buffer.getbuffer(), dtype=torch.uint8)
        length = torch.tensor([payload.numel()], dtype=torch.int64, device=device)
        payload = payload.to(device)
        dist.broadcast(length, src=src_rank, group=group, async_op=False)
        dist.broadcast(payload, src=src_rank, group=group, async_op=False)
    else:
        length = torch.zeros(1, dtype=torch.int64, device=device)
        dist.broadcast(length, src=src_rank, group=group, async_op=False)
        payload = torch.empty(int(length.item()), dtype=torch.uint8, device=device)
        dist.broadcast(payload, src=src_rank, group=group, async_op=False)
        obj = torch.load(io.BytesIO(payload.cpu().numpy()), map_location=device, weights_only=False)
    return obj


def consolidate_state_dict(optimizer, to=0):
    """Use the buffer transport only for this process's ZeRO consolidation.

    No installed PyTorch files are edited. Restore the original private helper
    on success or error. The training path invokes consolidation synchronously.
    """
    from torch.distributed.optim import zero_redundancy_optimizer as zero

    if not isinstance(optimizer, zero.ZeroRedundancyOptimizer):
        return optimizer.consolidate_state_dict(to=to)
    with _transport_lock:
        original = zero._broadcast_object
        zero._broadcast_object = _buffer_broadcast_object
        try:
            return optimizer.consolidate_state_dict(to=to)
        finally:
            zero._broadcast_object = original
