"""The JAX model must match Hugging Face Transformers."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import prompt_ids
from generate import generate
from model import forward, init_lora, load, logits

DIR = str(Path(__file__).parents[1] / "models/qwen2.5-0.5b-instruct")


@pytest.fixture(scope="module")
def m():
    cfg, params = load(DIR)
    ref = AutoModelForCausalLM.from_pretrained(DIR, dtype=torch.float32, attn_implementation="eager").eval()
    tok = AutoTokenizer.from_pretrained(DIR)
    return cfg, params, ref, prompt_ids(tok, "What are the symptoms of Wilms tumor?")


def test_logits_match(m):
    cfg, params, ref, ids = m
    ours = np.array(logits(params, forward(cfg, params, jnp.array([ids]))[0]))
    with torch.no_grad():
        theirs = ref(torch.tensor([ids])).logits.numpy()
    diff = np.abs(ours - theirs).max()
    print("max logit difference:", diff)
    assert diff < 1e-2


def test_cached_greedy_generation_matches(m):
    cfg, params, ref, ids = m
    ours = generate(cfg, params, ids, {151645, 151643}, max_new=40)
    with torch.no_grad():
        out = ref.generate(torch.tensor([ids]), max_new_tokens=40, do_sample=False,
                           repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
    theirs = [t for t in out[0, len(ids):].tolist() if t not in (151645, 151643)]
    assert ours == theirs


def test_untrained_adapter_changes_nothing(m):
    cfg, params, _, ids = m
    x = jnp.array([ids])
    a = forward(cfg, params, x)[0]
    b = forward(cfg, params, x, init_lora(jax.random.key(0), cfg))[0]
    assert jnp.allclose(a, b)
