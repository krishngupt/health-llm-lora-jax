"""Qwen2 decoder in pure JAX, with optional LoRA on the query and value projections.

Layer weights are stacked on a leading axis so lax.scan compiles one layer, not 24.
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from safetensors.flax import load_file


def load(model_dir, dtype=jnp.float32):
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    raw = load_file(str(model_dir / "model.safetensors"))
    n = cfg["num_hidden_layers"]

    def stack(name, transpose=False):
        ws = [raw[f"model.layers.{i}.{name}"].astype(dtype) for i in range(n)]
        return jnp.stack([w.T if transpose else w for w in ws])

    layers = {
        "in_norm": stack("input_layernorm.weight"),
        "post_norm": stack("post_attention_layernorm.weight"),
    }
    for p in ("q", "k", "v"):
        layers[p] = stack(f"self_attn.{p}_proj.weight", True)
        layers[p + "_bias"] = stack(f"self_attn.{p}_proj.bias")
    layers["o"] = stack("self_attn.o_proj.weight", True)
    for p in ("gate", "up", "down"):
        layers[p] = stack(f"mlp.{p}_proj.weight", True)
    params = {
        "embed": raw["model.embed_tokens.weight"].astype(dtype),
        "norm": raw["model.norm.weight"].astype(dtype),
        "layers": layers,
    }
    assert cfg["tie_word_embeddings"], "this loader expects tied embeddings"
    return cfg, params


def init_lora(key, cfg, rank=8):
    """B starts at zero, so an untrained adapter leaves the model unchanged."""
    n, d = cfg["num_hidden_layers"], cfg["hidden_size"]
    head = d // cfg["num_attention_heads"]
    out = {"q": d, "v": head * cfg["num_key_value_heads"]}
    lora = {}
    for name, k in zip(out, jax.random.split(key, len(out))):
        lora[name] = {
            "a": jax.random.normal(k, (n, d, rank)) / jnp.sqrt(rank),
            "b": jnp.zeros((n, rank, out[name])),
        }
    return lora


def init_cache(cfg, batch, max_len, dtype=jnp.float32):
    head = cfg["hidden_size"] // cfg["num_attention_heads"]
    shape = (cfg["num_hidden_layers"], batch, max_len, cfg["num_key_value_heads"], head)
    return {"k": jnp.zeros(shape, dtype), "v": jnp.zeros(shape, dtype)}


def rms_norm(x, w, eps):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * w


def rope(x, pos, theta):
    half = x.shape[-1] // 2
    ang = pos[:, None] * theta ** (-jnp.arange(half) / half)
    cos, sin = jnp.cos(ang)[None, :, None], jnp.sin(ang)[None, :, None]
    a, b = x[..., :half], x[..., half:]
    return jnp.concatenate([a * cos - b * sin, b * cos + a * sin], -1)


def forward(cfg, params, tokens, lora=None, lora_scale=2.0, cache=None, pos=0):
    """Return (hidden, cache). Pad on the right: causal masking hides later padding."""
    b, t = tokens.shape
    d, h, kv = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd, eps = d // h, cfg["rms_norm_eps"]
    positions = pos + jnp.arange(t)
    total = t if cache is None else cache["k"].shape[2]
    mask = positions[:, None] >= jnp.arange(total)[None]

    def proj(x, w, name):
        y = x @ w[name] + w[name + "_bias"]
        if "lora" in w and name in w["lora"]:
            ad = w["lora"][name]
            y = y + lora_scale * ((x @ ad["a"]) @ ad["b"])
        return y

    def layer(x, w):
        y = rms_norm(x, w["in_norm"], eps)
        q = rope(proj(y, w, "q").reshape(b, t, h, hd), positions, cfg["rope_theta"])
        k = rope(proj(y, w, "k").reshape(b, t, kv, hd), positions, cfg["rope_theta"])
        v = proj(y, w, "v").reshape(b, t, kv, hd)
        new = None
        if "cache" in w:
            k = jax.lax.dynamic_update_slice(w["cache"]["k"], k, (0, pos, 0, 0))
            v = jax.lax.dynamic_update_slice(w["cache"]["v"], v, (0, pos, 0, 0))
            new = {"k": k, "v": v}
        k, v = (jnp.repeat(z, h // kv, axis=2) for z in (k, v))
        att = jnp.einsum("bqhd,bkhd->bhqk", q, k) / jnp.sqrt(hd).astype(x.dtype)
        att = jax.nn.softmax(jnp.where(mask, att, -1e30), -1)
        x = x + jnp.einsum("bhqk,bkhd->bqhd", att, v).reshape(b, t, d) @ w["o"]
        y = rms_norm(x, w["post_norm"], eps)
        x = x + (jax.nn.silu(y @ w["gate"]) * (y @ w["up"])) @ w["down"]
        return x, new

    xs = dict(params["layers"])
    if lora is not None:
        xs["lora"] = lora
    if cache is not None:
        xs["cache"] = cache
    x, new_cache = jax.lax.scan(jax.checkpoint(layer), params["embed"][tokens], xs)
    return rms_norm(x, params["norm"], eps), new_cache


def logits(params, hidden):
    return hidden @ params["embed"].T
