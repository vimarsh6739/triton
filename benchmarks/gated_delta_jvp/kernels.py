"""Use the released FLA recurrent primal for one directional derivative."""

import triton
import triton.language as tl
from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd_kernel
from triton.experimental import Duplicated, fwddiff

# The outer FLA heuristic computes flags from optional pointers. This call specializes
# those flags for the five-input, zero-initial-state contract in FLA's JVP proposal.
fla_recurrent = fused_recurrent_gated_delta_rule_fwd_kernel.fn


@triton.jit
def recurrence(Q, K, V, G, Beta, O, T: tl.constexpr, H: tl.constexpr,
               WIDTH: tl.constexpr, TILE: tl.constexpr, SCALE: tl.constexpr):
    fla_recurrent(q=Q, k=K, v=V, g=G, gk=None, gv=None, beta=Beta,
                  A_log=None, dt_bias=None, o=O, h0=None, ht=None, cu_seqlens=None,
                  scale=SCALE, T=T, H=H, HV=H, K=WIDTH, V=WIDTH, BK=WIDTH, BV=TILE,
                  USE_G=True, USE_GK=False, USE_GV=False, USE_QK_L2NORM_IN_KERNEL=False,
                  IS_BETA_HEADWISE=True, USE_INITIAL_STATE=False, STORE_FINAL_STATE=False,
                  STATE_V_FIRST=False, IS_VARLEN=False, USE_GATE_IN_KERNEL=False,
                  HAS_DT_BIAS=False, APPLY_BETA_SIGMOID=False, ALLOW_NEG_EIGVAL=False)


generated = fwddiff(recurrence)


@triton.jit
def hand_jvp(Q, DQ, K, DK, V, DV, G, DG, Beta, DBeta, O, DO,
             T: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
             TILE: tl.constexpr, SCALE: tl.constexpr):
    pid = tl.program_id(0)
    blocks = tl.cdiv(WIDTH, TILE)
    head = (pid // blocks) % H
    batch = pid // (blocks * H)
    ik = tl.arange(0, WIDTH)
    iv = (pid % blocks) * TILE + tl.arange(0, TILE)
    state = tl.full((WIDTH, TILE), 0, tl.float32)
    tangent = tl.full((WIDTH, TILE), 0, tl.float32)
    for t in range(T):
        row = (batch * T + t) * H + head
        k = tl.load(K + row * WIDTH + ik)
        dk = tl.load(DK + row * WIDTH + ik)
        q = tl.load(Q + row * WIDTH + ik) * SCALE
        dq = tl.load(DQ + row * WIDTH + ik) * SCALE
        v = tl.load(V + row * WIDTH + iv)
        dv = tl.load(DV + row * WIDTH + iv)
        decay = tl.exp(tl.load(G + row))
        beta = tl.load(Beta + row)
        d_beta = tl.load(DBeta + row)
        state *= decay
        tangent = tangent * decay + state * tl.load(DG + row)
        residual = v - tl.sum(state * k[:, None], 0)
        d_residual = dv - tl.sum(tangent * k[:, None] + state * dk[:, None], 0)
        update = beta * residual
        d_update = d_beta * residual + beta * d_residual
        state += k[:, None] * update[None, :]
        tangent += dk[:, None] * update[None, :] + k[:, None] * d_update[None, :]
        tl.store(O + row * WIDTH + iv, tl.sum(state * q[:, None], 0))
        tl.store(DO + row * WIDTH + iv, tl.sum(tangent * q[:, None] + state * dq[:, None], 0))


def recurrent_jvp(inputs, directions, hand=False, *, tile=8, warps=1, derivative=generated):
    q, _, v, _, _ = inputs
    batch, length, heads, width = q.shape
    count = directions[0].shape[0]
    if width != 128 or length < 1 or count < 1:
        raise ValueError("expected a nonempty sequence, 128 channels and at least one direction")
    for x, dx, shape in zip(inputs, directions, (q.shape, q.shape, q.shape, q.shape[:-1], q.shape[:-1]), strict=True):
        if x.shape != shape or dx.shape != (count, *shape) or not x.is_contiguous() or not dx.is_contiguous():
            raise ValueError("inputs and directions must be contiguous with matching batch, time and head dimensions")
    value = v.new_empty(v.shape)
    result = v.new_empty((count, *v.shape))
    grid = (triton.cdiv(width, tile) * batch * heads,)
    options = dict(T=length, H=heads, WIDTH=width, TILE=tile, SCALE=width**-0.5, num_warps=warps, num_stages=3)
    for i in range(count):
        pairs = list(zip(inputs, (d[i] for d in directions))) + [(value, result[i])]
        if hand:
            hand_jvp[grid](*(x for pair in pairs for x in pair), **options)
        else:
            derivative[grid](*(Duplicated(x, dx) for x, dx in pairs), **options)
    return value, result
