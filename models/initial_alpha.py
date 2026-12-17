"""Per-solve lifecycle for the ICLR initial-state controller controls.

Both policies retain the exact state-and-time controller architecture. ``h0``
evaluates it once at (H0, t0); ``h0t`` fixes H0 while supplying solver time.
The cached tensors stay differentiable and never survive a solver call.
"""
from contextlib import contextmanager


INITIAL_ALPHA_MODES = frozenset({"h0", "h0t"})


@contextmanager
def initial_alpha_scope(field, h0, t0, *, adjoint=False):
    if field.alpha_mode not in INITIAL_ALPHA_MODES:
        yield
        return
    if adjoint:
        raise ValueError(
            "h0/h0t controls require adjoint=False: their differentiable initial "
            "state is scoped to one ordinary odeint solve."
        )
    if field.attention is None:
        raise ValueError("h0/h0t controls require learn_alpha=True")
    if field._initial_state is not None:
        raise RuntimeError("An initial-state controller solve is already active")
    field._initial_state = h0
    try:
        if field.alpha_mode == "h0":
            field._initial_alpha = field.attention(
                h0, t0, pool_mask=getattr(field, "pool_mask", None)
            )
        yield
    finally:
        field._initial_state = None
        field._initial_alpha = None


def initial_alpha(field, h, t):
    if field._initial_state is None:
        raise RuntimeError("h0/h0t controllers require an active initial_alpha_scope")
    if h.shape != field._initial_state.shape:
        raise ValueError("Initial and current integration state shapes differ")
    if field.alpha_mode == "h0":
        return field._initial_alpha
    return field.attention(
        field._initial_state, t, pool_mask=getattr(field, "pool_mask", None)
    )
