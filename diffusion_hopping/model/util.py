import torch


def scatter_add(src, index, dim=0, dim_size=None):
    if dim < 0:
        dim += src.ndim
    if dim < 0 or dim >= src.ndim:
        raise ValueError(f"dim must be in [0, {src.ndim}), got {dim}")

    if src.shape[dim] != index.numel():
        raise ValueError(
            f"index length {index.numel()} must match src.shape[{dim}] {src.shape[dim]}"
        )

    src_front = src.movedim(dim, 0)
    index = index.reshape(-1).to(device=src.device, dtype=torch.long)

    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0

    out = src_front.new_zeros((dim_size, *src_front.shape[1:]))
    if index.numel() > 0:
        out.index_add_(0, index, src_front)

    return out.movedim(0, dim)


def scatter_mean(src, index, dim=0, dim_size=None):
    summed = scatter_add(src, index, dim=dim, dim_size=dim_size)

    if dim < 0:
        dim += src.ndim

    index = index.reshape(-1).to(device=src.device, dtype=torch.long)
    count_dtype = summed.dtype if torch.is_floating_point(summed) else torch.float32
    counts = torch.zeros(summed.shape[dim], dtype=count_dtype, device=src.device)
    if index.numel() > 0:
        counts.index_add_(0, index, torch.ones_like(index, dtype=count_dtype))

    view_shape = [1] * summed.ndim
    view_shape[dim] = counts.shape[0]
    counts = counts.view(view_shape).clamp_min_(1)

    mean = summed / counts
    if not torch.is_floating_point(summed):
        mean = mean.to(summed.dtype)

    return mean


def centered_batch(x, batch, mask=None, dim_size=None):
    if mask is None:
        mean = scatter_mean(x, batch, dim=0)
    else:
        mean = scatter_mean(
            x[mask], batch[mask], dim=0, dim_size=dim_size
        )
    return x - mean[batch]


def skip_computation_on_oom(return_value=None, error_message=None):
    def decorator(func):
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except RuntimeError as e:
                if "out of memory" in str(e):
                    if error_message is not None:
                        print(error_message)
                    return return_value
                else:
                    raise e

        return wrapper

    return decorator
