from __future__ import annotations

import os

import torch
import torch.distributed as dist


def initialize_distributed(backend: str = "nccl") -> tuple[int, int, int]:
    if "RANK" not in os.environ:
        return 0, 1, 0
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    process_rank = dist.get_rank()
    process_world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return process_rank, process_world, local_rank


def configure_deterministic_runtime() -> None:
    """Deterministic CUDA/cuDNN settings for this process."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (":4096:8", ":16:8"):
        raise ValueError("deterministic codec requires a supported CUBLAS_WORKSPACE_CONFIG")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_for_local_rank(local_rank: int) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", int(local_rank))
    return torch.device("cpu")


def _fp64_gradient_average(process_group, bucket):
    """All-reduce gradients in FP64 and round once, so the result does not depend on the DDP bucket layout.

    DDP rebuilds its buckets after the first iteration, so a resumed run would otherwise differ from an
    uninterrupted one. (No annotations: torch inspects the hook's signature.)
    """
    gradient = bucket.buffer()
    work = gradient.double()
    world = dist.get_world_size(group=process_group)
    future = dist.all_reduce(work, group=process_group, async_op=True).get_future()
    return future.then(lambda result: result.value()[0].div_(world).to(gradient.dtype))


def wrap_ddp(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    if not dist.is_initialized():
        return model
    # broadcast_buffers=False also skips DDP's initial buffer sync; broadcast once so that the not yet
    # initialized RVQ embeddings (random per rank) agree.
    with torch.no_grad():
        for buffer in model.buffers():
            if buffer.numel():
                dist.broadcast(buffer, src=0)
    wrapped = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[device.index] if device.type == "cuda" else None,
        output_device=device.index if device.type == "cuda" else None,
        find_unused_parameters=False,
        # Normalization buffers are identical on every rank and RVQ updates synchronize explicitly.
        broadcast_buffers=False,
    )
    wrapped.register_comm_hook(None, _fp64_gradient_average)
    return wrapped
