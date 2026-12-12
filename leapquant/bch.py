"""BCH-Alt reconstruction: packed INT4 boundaries and FP32 vector buffers.

Reference PyTorch arithmetic, not a packed low-bit compute kernel. H = D H0;
right and left transforms deliberately retain their distinct transpose order.
"""
import torch
from benchmark_artifacts.qwen35_leapquant_tinybench.state_adapter import StateAdapter, tensor_bytes

from leapquant.study.config import BCH_ARMS as ARMS, BCH_SPEC as SPEC
FORMAT = SPEC['format']

def fwht(x, axis=-1):
    """Normalized Sylvester butterfly; no dense H allocation/cache."""
    z = x.movedim(axis, -1)
    n = z.shape[-1]
    if n < 1 or n & (n-1):
        raise ValueError('FWHT dimension must be a power of two')
    width = 1
    while width < n:
        t = z.reshape(*z.shape[:-1], -1, 2, width)
        a, b = t.unbind(-2)
        z = torch.stack((a+b, a-b), -2).reshape_as(z)
        width *= 2
    return (z * (n ** -0.5)).movedim(-1, axis)


def signs(layer, heads, dk, dv):
    # Separate CPU generator: never consumes model/sampling RNG. Layer-indexed
    # stream makes discovery order irrelevant.
    gen = torch.Generator(device='cpu').manual_seed(5540 + 1000003 * int(layer))
    return tuple((torch.randint(0, 2, (heads, d), generator=gen)*2-1).float() for d in (dk, dv))


def pack(codes):
    if codes.shape[-1] % 2 or bool(((codes < -8) | (codes > 7)).any()):
        raise ValueError('Signed nibble shape/range')
    c = codes.to(torch.int16) & 15
    return (c[..., ::2] | (c[..., 1::2] << 4)).to(torch.uint8)


def unpack(packed):
    c = torch.stack((packed & 15, packed >> 4), -1).flatten(-2).to(torch.int16)
    return torch.where(c >= 8, c-16, c).float()


class Transform:
    def __init__(self, wk, wv, sk, sv, rotate=True):
        self.wk, self.wv = wk.float(), wv.float()
        self.sk, self.sv = sk.float(), sv.float()
        if (self.wk.shape != self.sk.shape or self.wv.shape != self.sv.shape
                or not all(bool(torch.isfinite(t).all()) for t in self.tensors())
                or bool((self.wk <= 0).any() or (self.wv <= 0).any())
                or not bool((self.sk.abs() == 1).all() and (self.sv.abs() == 1).all())):
            raise ValueError('Invalid transform vectors')
        self.ik, self.iv = self.wk.reciprocal(), self.wv.reciprocal()
        self.rotate = rotate

    def tensors(self):
        return (self.wk, self.wv, self.sk, self.sv) + ((self.ik, self.iv) if hasattr(self, 'ik') else ())

    def forward(self, s):
        z = s * self.wk[..., :, None] * self.wv[..., None, :]
        if self.rotate:
            z = fwht(z, -2) * self.sk[..., :, None]
            z = fwht(z * self.sv[..., None, :], -1)
        return z

    def inverse(self, z):
        if self.rotate:
            z = fwht(z, -1) * self.sv[..., None, :]
            z = fwht(z * self.sk[..., :, None], -2)
        return z * self.ik[..., :, None] * self.iv[..., None, :]

    def read(self, z, x):
        q = x * self.ik
        if self.rotate:
            q = fwht(q) * self.sk
        out = (q.unsqueeze(-2) @ z).squeeze(-2)
        if self.rotate:
            out = fwht(out) * self.sv
        return out * self.iv


class Boundary:
    def __init__(self, state, transform, group=32):
        self.transform, self.group = transform, group
        z = transform.forward(state.float())
        if group < 2 or group % 2 or z.shape[-1] % group:
            raise ValueError('VALUE dimension must divide even group size')
        blocks = z.unflatten(-1, (-1, group))
        maxabs = blocks.abs().amax(-1, keepdim=True)
        self.scale = torch.where(maxabs == 0, torch.ones_like(maxabs), maxabs / 7)
        self.codes = pack((blocks / self.scale).round().clamp(-7, 7).flatten(-2))
        self.workspace_bytes = z.numel() * 4

    def dequantize(self):
        out = (unpack(self.codes).unflatten(-1, (-1, self.group)) * self.scale).flatten(-2)
        self.workspace_bytes = tensor_bytes(out)
        return out

    def restore(self):
        return self.transform.inverse(self.dequantize())

    def read(self, x):
        return self.transform.read(self.dequantize(), x)


class Window:
    def __init__(self, transform, size=16, group=32):
        self.transform, self.size, self.group = transform, size, group
        self.boundary = self.buffer = None
        self.pending = self.boundaries = 0

    def start(self, state):
        self.boundary = Boundary(state, self.transform, self.group)
        self.boundaries += 1
        self.pending = 0
        if self.buffer is None:
            b, h, dk, dv = state.shape
            self.buffer = (state.new_empty(b, h, self.size, dtype=torch.float32),
                           state.new_empty(b, h, dk, self.size, dtype=torch.float32),
                           state.new_empty(b, h, self.size, dv, dtype=torch.float32))

    def _suffix(self):
        logs = self.buffer[0][..., :self.pending]
        suffix = logs.flip(-1).cumsum(-1).flip(-1)
        after = torch.cat((suffix[..., 1:], torch.zeros_like(suffix[..., :1])), -1)
        return suffix, after

    def read(self, x, gate):
        out = self.boundary.read(x)
        n = self.pending
        if not n:
            return out * gate.exp().unsqueeze(-1)
        suffix, after = self._suffix()
        _, keys, updates = self.buffer
        out = out * (suffix[..., 0] + gate).exp().unsqueeze(-1)
        weights = (x.unsqueeze(-1) * keys[..., :n]).sum(-2) * (after + gate.unsqueeze(-1)).exp()
        return out + (weights.unsqueeze(-2) @ updates[..., :n, :]).squeeze(-2)

    def materialize(self):
        state = self.boundary.restore()
        if self.pending:
            suffix, after = self._suffix()
            _, keys, updates = self.buffer
            state.mul_(suffix[..., :1, None].exp())
            state.add_((keys[..., :self.pending] * after.exp().unsqueeze(-2)) @ updates[..., :self.pending, :])
        return state

    def step(self, q, k, v, gate, beta):
        correction = (v - self.read(k, gate)) * beta.unsqueeze(-1)
        out = self.read(q, gate) + correction * (q*k).sum(-1, keepdim=True)
        logs, keys, updates = self.buffer
        n = self.pending
        logs[..., n].copy_(gate); keys[..., n].copy_(k); updates[..., n, :].copy_(correction)
        self.pending += 1
        if self.pending == self.size:
            self.start(self.materialize())
        return out

    def components(self):
        c = self.boundary
        # Transform vectors are per-head allocations shared across batch rows.
        return dict(packed_codes=tensor_bytes(c.codes) if c else 0,
                    group_scales=tensor_bytes(c.scale) if c else 0,
                    transform_vectors=sum(tensor_bytes(t) for t in self.transform.tensors()),
                    fp32_update_buffers=sum(tensor_bytes(t) for t in self.buffer) if self.buffer else 0)

    def bytes(self):
        p = self.components(); total = sum(p.values())
        return total, total, p['fp32_update_buffers']


class BCHAdapter(StateAdapter):
    def __init__(self, model, arm, vectors):
        if arm not in ARMS:
            raise ValueError('Unknown BCH family arm')
        self.arm, self.vectors = arm, vectors
        super().__init__(model, 'leap4', window=16, rank=0, window_factory=self._window)

    def _window(self, idx, entry):
        h, dk, dv = self.geometry[idx]
        device = next(self.model.parameters()).device
        v = self.vectors[str(idx)]
        t = Transform(*(v[name].to(device=device, dtype=torch.float32) for name in ('wk','wv','sk','sv')),
                      rotate=self.arm != ARMS[3])
        if t.wk.shape != (h, dk) or t.wv.shape != (h, dv):
            raise ValueError('Artifact transform geometry mismatch')
        return Window(t)

    def stats(self):
        if not self.layers or len(set(self.decode_steps.values())) != 1:
            raise RuntimeError('Missing/inconsistent BCH telemetry')
        if any(l.recurrent_states is not None for l in self.layers.values()):
            raise RuntimeError('Persistent dense shadow')
        ws = list(self.windows.values())
        if any(w.boundary is None or w.boundary.codes.dtype != torch.uint8 for w in ws):
            raise RuntimeError('Missing packed boundary')
        actual, logical, buf = map(sum, zip(*(w.bytes() for w in ws)))
        return dict(mode=self.arm, arm=self.arm, linear_layers=len(ws), recurrent_state_dtype='uint8',
                    code_bits=4, state_quantized=True, quantization_boundaries=sum(w.boundaries for w in ws),
                    decode_steps=min(self.decode_steps.values()), batch_size=next(iter(self.layers.values())).conv_states.shape[0],
                    recurrent_state_bytes=actual, logical_packed_state_bytes=logical, window=16, compensators=0,
                    format=FORMAT, effective_layers={str(i): dict(bits=4, window=16) for i in self.layers},
                    correction_buffer_bytes=buf,
                    dequant_workspace_bytes=sum(w.boundary.workspace_bytes for w in ws),
                    workspace_note='per-layer FP32 unpack sizes summed; transient; GPU allocator peaks include other temporaries')
