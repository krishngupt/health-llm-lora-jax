"""Greedy generation with a key-value cache."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from model import forward, init_cache, logits


@partial(jax.jit, static_argnums=0)
def _step(cfg_items, params, lora, tokens, cache, pos, last):
    hidden, cache = forward(dict(cfg_items), params, tokens, lora, cache=cache, pos=pos)
    return jnp.argmax(logits(params, hidden[:, last]), -1), cache


def freeze(cfg):
    keys = ("hidden_size", "num_attention_heads", "num_key_value_heads",
            "num_hidden_layers", "rms_norm_eps", "rope_theta")
    return tuple((k, cfg[k]) for k in keys)


def generate(cfg, params, ids, stop_ids, lora=None, max_new=256):
    n = len(ids)
    width = -(-n // 64) * 64  # pad prompts to multiples of 64 to limit recompiles
    max_len = -(-(width + max_new) // 256) * 256
    tokens = np.zeros((1, width), np.int32)
    tokens[0, :n] = ids
    cache = init_cache(cfg, 1, max_len)
    fc = freeze(cfg)
    tok, cache = _step(fc, params, lora, jnp.array(tokens), cache, 0, n - 1)
    out = []
    for i in range(max_new):
        t = int(tok[0])
        if t in stop_ids:
            break
        out.append(t)
        tok, cache = _step(fc, params, lora, tok[:, None], cache, n + i, 0)
    return out
