import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
from transformers import Qwen2ForCausalLM, Qwen2Config
from transformers.cache_utils import Cache, DynamicLayer


class NeuralMemory(nn.Module):
    def __init__(self, head_dim: int, num_heads: int, chunk_size: int = 64, hidden_mult: int = 2):
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.chunk_size = chunk_size
        hidden = head_dim * hidden_mult

        self.w1_init = nn.Parameter(torch.randn(num_heads, head_dim, hidden) * 0.02)
        self.b1_init = nn.Parameter(torch.zeros(num_heads, hidden))
        self.w2_init = nn.Parameter(torch.randn(num_heads, hidden, head_dim) * 0.02)
        self.b2_init = nn.Parameter(torch.zeros(num_heads, head_dim))

        self.lr_gate = nn.Linear(head_dim, 1, bias=True)
        self.decay_gate = nn.Linear(head_dim, 1, bias=True)
        self.momentum_gate = nn.Linear(head_dim, 1, bias=True)
        nn.init.constant_(self.lr_gate.bias, -2.0)
        nn.init.constant_(self.decay_gate.bias, -2.0)
        nn.init.constant_(self.momentum_gate.bias, 0.0)

    def init_state(self, batch_size: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        weights = {
            "w1": self.w1_init.unsqueeze(0).expand(batch_size, -1, -1, -1),
            "b1": self.b1_init.unsqueeze(0).expand(batch_size, -1, -1),
            "w2": self.w2_init.unsqueeze(0).expand(batch_size, -1, -1, -1),
            "b2": self.b2_init.unsqueeze(0).expand(batch_size, -1, -1),
        }
        momentum = {name: torch.zeros_like(t) for name, t in weights.items()}
        return weights, momentum

    @staticmethod
    def _mlp_forward(weights: Dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        h = torch.einsum('bhcd,bhdf->bhcf', x, weights["w1"]) + weights["b1"].unsqueeze(2)
        h = F.silu(h)
        return torch.einsum('bhcf,bhfd->bhcd', h, weights["w2"]) + weights["b2"].unsqueeze(2)

    @staticmethod
    def _surprise_grads(
        weights: Dict[str, torch.Tensor],
        k: torch.Tensor,
        v: torch.Tensor,
        compute_dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        B, H, C, d = k.shape
        W1, b1, W2, b2 = weights["w1"], weights["b1"], weights["w2"], weights["b2"]

        cd = compute_dtype if compute_dtype is not None else k.dtype
        kf, vf = k.to(cd), v.to(cd)
        W1f, b1f, W2f, b2f = W1.to(cd), b1.to(cd), W2.to(cd), b2.to(cd)

        z1 = torch.einsum('bhcd,bhdf->bhcf', kf, W1f) + b1f.unsqueeze(2)
        sig = torch.sigmoid(z1)
        a1 = z1 * sig
        pred = torch.einsum('bhcf,bhfd->bhcd', a1, W2f) + b2f.unsqueeze(2)

        gpred = (2.0 / (B * H * C * d)) * (pred - vf)
        gW2 = torch.einsum('bhcf,bhcd->bhfd', a1, gpred)
        gb2 = gpred.sum(dim=2)
        ga1 = torch.einsum('bhcd,bhfd->bhcf', gpred, W2f)
        silu_grad = sig * (1.0 + z1 * (1.0 - sig))
        gz1 = ga1 * silu_grad
        gW1 = torch.einsum('bhcd,bhcf->bhdf', kf, gz1)
        gb1 = gz1.sum(dim=2)

        return {"w1": gW1, "b1": gb1, "w2": gW2, "b2": gb2}

    def update_weights(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        weights: Dict[str, torch.Tensor],
        momentum: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B, H, C, d = k.shape

        grads = self._surprise_grads(weights, k, v)

        k_summary = k.mean(dim=2)
        eta = torch.sigmoid(self.momentum_gate(k_summary))
        theta = torch.sigmoid(self.lr_gate(k_summary))
        alpha = torch.sigmoid(self.decay_gate(k_summary))

        new_weights, new_momentum = {}, {}
        for name, w in weights.items():
            extra_dims = (1,) * (w.dim() - 2)
            eta_b = eta.reshape(B, H, *extra_dims)
            theta_b = theta.reshape(B, H, *extra_dims)
            alpha_b = alpha.reshape(B, H, *extra_dims)

            g = grads[name].to(w.dtype)
            m_new = eta_b * momentum[name] - theta_b * g
            new_momentum[name] = m_new
            new_weights[name] = (1 - alpha_b) * w + m_new

        return new_weights, new_momentum

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        weights: Dict[str, torch.Tensor],
        momentum: Dict[str, torch.Tensor],
        create_graph: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        new_weights, new_momentum = self.update_weights(k, v, weights, momentum)
        output = self._mlp_forward(new_weights, q)
        return output, new_weights, new_momentum


class LizaMemoryLayer(DynamicLayer):
    def __init__(self, memory_type: str, chunk_size: int):
        super().__init__()
        self.memory_type = memory_type
        self.chunk_size = chunk_size
        self.neural_weights: Optional[Dict[str, torch.Tensor]] = None
        self.neural_momentum: Optional[Dict[str, torch.Tensor]] = None
        self.pending_k: Optional[torch.Tensor] = None
        self.pending_v: Optional[torch.Tensor] = None
        self.pending_count: int = 0
        self.total_tokens_seen: int = 0


def make_titans_cache(model: Qwen2ForCausalLM) -> Cache:
    layers = []
    for layer in model.model.layers:
        attn = layer.self_attn
        if not isinstance(attn, LiZAttention):
            raise ValueError(
                "make_titans_cache() requires a model wrapped by "
                "inject_titans_memory() (LiZAttention layers); got "
                f"{type(attn).__name__}. For a plain baseline model, just call "
                "model.generate(..., use_cache=True) -- no custom cache needed."
            )
        layers.append(LizaMemoryLayer(memory_type=attn.memory_type, chunk_size=attn.chunk_size))
    return Cache(layers=layers)


def _extract_token_validity(attention_mask, S: int) -> Optional[torch.Tensor]:
    if attention_mask is None:
        return None
    kv_offset = attention_mask.shape[-1] - S
    idx = torch.arange(S, device=attention_mask.device)
    diag = attention_mask[:, 0, idx, kv_offset + idx]
    return diag if diag.dtype == torch.bool else diag > -1e9


def _get_liza_cache_layer(past_key_values, layer_idx: int) -> Optional[LizaMemoryLayer]:
    if past_key_values is None:
        return None
    cache_layers = getattr(past_key_values, "layers", None)
    if cache_layers is None or layer_idx >= len(cache_layers):
        return None
    layer = cache_layers[layer_idx]
    return layer if isinstance(layer, LizaMemoryLayer) else None


class LiZAttention(nn.Module):
    def __init__(
        self,
        base_attn: nn.Module,
        config: Qwen2Config,
        layer_idx: int,
        memory_type: str = "neural",
        chunk_size: int = 64,
        n_mem_hidden_mult: int = 2,
        memory_bptt_window: int = 2,
        gate_init_bias: float = -4.0,
    ):
        super().__init__()
        self.base_attn = base_attn
        self.layer_idx = layer_idx
        self.memory_type = memory_type
        self.chunk_size = chunk_size
        self.memory_bptt_window = memory_bptt_window

        H = config.num_attention_heads
        Hkv = config.num_key_value_heads
        d = config.hidden_size // H
        D = config.hidden_size

        self._num_heads = H
        self._num_kv_heads = Hkv
        self._head_dim = d
        self._hidden_size = D
        self._groups = H // Hkv

        self.q_norm = nn.RMSNorm(d, eps=1e-6)
        self.k_norm = nn.RMSNorm(d, eps=1e-6)

        self.gate_proj = nn.Linear(D, D, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, gate_init_bias)

        if memory_type == "neural":
            self.memory = NeuralMemory(d, H, chunk_size, hidden_mult=n_mem_hidden_mult)
        else:
            raise ValueError(f"Unknown memory_type: {memory_type!r}")

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        B, S, D = hidden_states.shape
        H, Hkv, d, groups = (
            self._num_heads, self._num_kv_heads,
            self._head_dim, self._groups,
        )

        _proj: Dict[str, torch.Tensor] = {}
        def _make_proj_hook(key):
            def _hook(*args):
                _proj[key] = args[2]
            return _hook

        _hooks = [
            self.base_attn.q_proj.register_forward_hook(_make_proj_hook('q')),
            self.base_attn.k_proj.register_forward_hook(_make_proj_hook('k')),
            self.base_attn.v_proj.register_forward_hook(_make_proj_hook('v')),
        ]
        try:
            attn_outputs = self.base_attn(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        finally:
            for h in _hooks:
                h.remove()

        if isinstance(attn_outputs, tuple):
            attn_out, rest = attn_outputs[0], attn_outputs[1:]
        else:
            attn_out, rest = attn_outputs, ()

        q = _proj['q'].view(B, S, H, d)
        k = _proj['k'].view(B, S, Hkv, d)
        v = _proj['v'].view(B, S, Hkv, d)

        if groups > 1:
            k = k.repeat_interleave(groups, dim=2).contiguous()
            v = v.repeat_interleave(groups, dim=2).contiguous()

        q = self.q_norm(q)
        k = self.k_norm(k)

        token_valid = _extract_token_validity(attention_mask, S)
        if token_valid is not None and not token_valid.all():
            valid = token_valid.to(k.dtype).view(B, S, 1, 1)
            k = k * valid
            v = v * valid

        liza_cache = _get_liza_cache_layer(past_key_values, self.layer_idx)
        if liza_cache is not None:
            mem_out = self._memory_incremental(q, k, v, B, S, liza_cache, position_ids)
        else:
            mem_out = self._neural_memory_chunk_loop(q, k, v, B, S)

        mem_out = mem_out.reshape(B, S, D)
        mem_out = self.base_attn.o_proj(mem_out)

        mem_out = mem_out / (
            mem_out.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        )

        gate = torch.sigmoid(self.gate_proj(hidden_states))
        output = gate * mem_out + (1.0 - gate) * attn_out

        return (output,) + rest if rest else output

    def _neural_memory_chunk_loop(self, q, k, v, B, S):
        weights, momentum = self.memory.init_state(B)
        outputs = []
        starts = list(range(0, S, self.chunk_size))
        n_chunks = len(starts)
        window = self.memory_bptt_window
        for i, start in enumerate(starts):
            end = min(start + self.chunk_size, S)
            qc = q[:, start:end].transpose(1, 2)
            kc = k[:, start:end].transpose(1, 2)
            vc = v[:, start:end].transpose(1, 2)
            out_c, weights, momentum = self.memory(qc, kc, vc, weights, momentum)
            outputs.append(out_c.transpose(1, 2))

            truncate = (window is not None and window > 0
                        and (n_chunks - (i + 1)) >= window)
            if truncate:
                weights = {name: w.detach() for name, w in weights.items()}
                momentum = {name: m.detach() for name, m in momentum.items()}
        return torch.cat(outputs, dim=1)

    def _memory_incremental(self, q, k, v, B, S, cache: "LizaMemoryLayer", position_ids):
        if position_ids is None:
            raise RuntimeError(
                "Persistent-memory generation requires position_ids (used to "
                "detect neural-memory chunk boundaries and sanity-check the "
                "cache is fed a contiguous token stream). model.generate() "
                "always supplies this -- check the caller."
            )
        end_pos = int(position_ids[:, -1].max().item())
        expected_end = cache.total_tokens_seen + S - 1
        if end_pos != expected_end:
            raise RuntimeError(
                f"Titans persistent cache desync at layer {self.layer_idx}: expected "
                f"this call to end at absolute position {expected_end} "
                f"(= {cache.total_tokens_seen} tokens already seen + {S} new), got "
                f"position_ids ending at {end_pos}. This cache does not support "
                f"non-contiguous calls (crop / rollback / beam-reorder)."
            )
        out = self._neural_memory_incremental_step(q, k, v, cache)
        cache.total_tokens_seen += S
        return out

    def _neural_memory_incremental_step(self, q, k, v, cache: "LizaMemoryLayer"):
        B, S, H, d = q.shape
        cs = self.chunk_size

        if cache.neural_weights is None:
            cache.neural_weights, cache.neural_momentum = self.memory.init_state(B)
            cache.pending_k = k.new_zeros(B, H, 0, d)
            cache.pending_v = v.new_zeros(B, H, 0, d)
            cache.pending_count = 0

        outputs = []
        pos = 0
        while pos < S:
            room = cs - cache.pending_count
            take = min(room, S - pos)

            q_slice = q[:, pos:pos + take].transpose(1, 2)
            out_slice = self.memory._mlp_forward(cache.neural_weights, q_slice)
            outputs.append(out_slice.transpose(1, 2))

            k_slice = k[:, pos:pos + take].transpose(1, 2)
            v_slice = v[:, pos:pos + take].transpose(1, 2)
            cache.pending_k = torch.cat([cache.pending_k, k_slice], dim=2)
            cache.pending_v = torch.cat([cache.pending_v, v_slice], dim=2)
            cache.pending_count += take
            pos += take

            if cache.pending_count == cs:
                new_w, new_m = self.memory.update_weights(
                    cache.pending_k, cache.pending_v,
                    cache.neural_weights, cache.neural_momentum,
                )
                cache.neural_weights, cache.neural_momentum = new_w, new_m
                cache.pending_k = k.new_zeros(B, H, 0, d)
                cache.pending_v = v.new_zeros(B, H, 0, d)
                cache.pending_count = 0

        return torch.cat(outputs, dim=1)


def inject_titans_memory(
    model: Qwen2ForCausalLM,
    memory_type: str = "neural",
    chunk_size: int = 64,
    n_mem_hidden_mult: int = 2,
    memory_bptt_window: int = 2,
    gate_init_bias: float = -4.0,
) -> Qwen2ForCausalLM:
    config = model.config
    target_dtype = next(model.parameters()).dtype
    target_device = next(model.parameters()).device

    for layer_idx, layer in enumerate(model.model.layers):
        layer.self_attn = LiZAttention(
            base_attn=layer.self_attn,
            config=config,
            layer_idx=layer_idx,
            memory_type=memory_type,
            chunk_size=chunk_size,
            n_mem_hidden_mult=n_mem_hidden_mult,
            memory_bptt_window=memory_bptt_window,
            gate_init_bias=gate_init_bias,
        ).to(device=target_device, dtype=target_dtype)

    n_layers = len(model.model.layers)
    total_p = sum(p.numel() for p in model.parameters())
    new_p = sum(
        p.numel()
        for layer in model.model.layers
        for p in list(layer.self_attn.memory.parameters())
                + list(layer.self_attn.q_norm.parameters())
                + list(layer.self_attn.k_norm.parameters())
                + list(layer.self_attn.gate_proj.parameters())
    )

    print(f"Titans memory ({memory_type}) injected into {n_layers} layers")
    print(f"  New parameters : {new_p:,}")
    print(f"  Total parameters: {total_p:,}")

    return model
