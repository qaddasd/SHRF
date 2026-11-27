"""Differentiable segmented prefixes with query events before same-time writes."""
import torch


def sort_by_group_time(group, time):
    order = time.argsort(stable=True)
    return order[group[order].argsort(stable=True)]


def _segmented_inclusive_scan(values_f64, group_sorted):
    """Exact segment-reset inclusive sum in FP64 using a 2-level blocked scan."""
    n = values_f64.shape[0]
    if n <= 64:
        inclusive = values_f64
        zero = inclusive.new_zeros(())
        offset = 1
        while offset < n:
            same = (group_sorted[offset:] == group_sorted[:-offset]).reshape(-1, *([1] * (values_f64.ndim - 1)))
            carried = torch.where(same, inclusive[:-offset], zero)
            inclusive = torch.cat((inclusive[:offset], inclusive[offset:] + carried), dim=0)
            offset *= 2
        return inclusive

    block = 32
    rem = n % block
    pad = (block - rem) if rem else 0
    if pad:
        pad_val = values_f64.new_zeros((pad, *values_f64.shape[1:]))
        # Use a sentinel group distinct from the last valid group so padded tail stays isolated.
        sentinel = torch.where(group_sorted[-1:] != 0,
                               group_sorted.new_zeros(pad),
                               group_sorted.new_ones(pad))
        vals = torch.cat((values_f64, pad_val), dim=0)
        grps = torch.cat((group_sorted, sentinel), dim=0)
    else:
        vals, grps = values_f64, group_sorted
    m = vals.shape[0] // block
    tail_shape = vals.shape[1:]
    vals_b = vals.reshape(m, block, *tail_shape)
    grps_b = grps.reshape(m, block)
    zero = vals.new_zeros(())
    extra_dims = (1,) * len(tail_shape)
    offset = 1
    while offset < block:
        same = (grps_b[:, offset:] == grps_b[:, :-offset]).reshape(m, block - offset, *extra_dims)
        carried = torch.where(same, vals_b[:, :-offset], zero)
        vals_b = torch.cat((vals_b[:, :offset], vals_b[:, offset:] + carried), dim=1)
        offset *= 2

    tail_vals = _segmented_inclusive_scan(vals_b[:, -1], grps_b[:, -1])
    head_matches_prev = grps_b[1:, 0] == grps_b[:-1, -1]
    carry = torch.where(head_matches_prev.reshape(m - 1, *extra_dims), tail_vals[:-1], zero)
    carry = torch.cat((vals.new_zeros((1, *tail_shape)), carry), dim=0)
    matches_head = (grps_b == grps_b[:, :1]).reshape(m, block, *extra_dims)
    vals_b = vals_b + torch.where(matches_head, carry.unsqueeze(1), zero)
    return vals_b.reshape(m * block, *tail_shape)[:n]


class _ExclusiveSegmentedCumsum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, group_sorted):
        ctx.save_for_backward(group_sorted)
        ctx.input_dtype = values.dtype
        if values.shape[0] == 0:
            return values.clone()
        inclusive = _segmented_inclusive_scan(values.detach().to(torch.float64), group_sorted)
        zero = inclusive.new_zeros(())
        exclusive = torch.cat((torch.zeros_like(inclusive[:1]), inclusive[:-1]), dim=0)
        first = torch.cat((torch.ones(1, dtype=torch.bool, device=values.device),
                           group_sorted[1:] != group_sorted[:-1]))
        first = first.reshape(-1, *([1] * (values.ndim - 1)))
        return torch.where(first, zero, exclusive).to(values.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (group_sorted,) = ctx.saved_tensors
        if grad_output.shape[0] == 0:
            return grad_output.clone(), None
        grad_in = _ExclusiveSegmentedCumsum.apply(grad_output.flip(0), group_sorted.flip(0)).flip(0)
        return grad_in.to(ctx.input_dtype), None


def exclusive_segmented_cumsum(values, group_sorted):
    return _ExclusiveSegmentedCumsum.apply(values, group_sorted)


def causal_prefix(read_group, write_group, write_rows):
    """Groups [B,C,E,K]; writes [B,C,E,K,S], independent read/write beam widths."""
    C = read_group.shape[1]
    time = torch.arange(C, device=read_group.device).view(1, C, 1, 1)
    read_event = (read_group*(2*C) + 2*time).reshape(-1)
    write_event = (write_group*(2*C) + 2*time + 1).reshape(-1)
    event = torch.cat((read_event, write_event))
    order = event.argsort(stable=True)
    rows = torch.cat((write_rows.new_zeros((read_event.numel(), write_rows.shape[-1])),
                      write_rows.flatten(0, -2)), dim=0)
    prefix = exclusive_segmented_cumsum(rows[order], event[order] // (2*C))
    out = torch.empty_like(prefix).index_copy(0, order, prefix)
    return out[:read_event.numel()].reshape(*read_group.shape, write_rows.shape[-1])


def coalesce_rows(group, values):
    """Return one FP64-accumulated update per distinct node."""
    if group.shape[0] == 0:
        return group, values
    order = group.argsort(stable=True)
    nodes, lengths = group[order].unique_consecutive(return_counts=True)
    sums = torch.segment_reduce(values[order].to(torch.float64), "sum", lengths=lengths)
    return nodes, sums.to(values.dtype)
