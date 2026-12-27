import numpy as np
import pytest

from tinymamba.data import CharTokenizer
from tinymamba.mamba_block import MambaConfig, MambaLM
from tinymamba.sample import generate, sample_next
from tinymamba.transformer import TransformerConfig, TransformerLM

TOK = CharTokenizer("abcdefgh \n")


def models():
    return [MambaLM(MambaConfig(TOK.vocab_size, d_model=8, n_layers=1, d_state=4), seed=1),
            TransformerLM(TransformerConfig(TOK.vocab_size, d_model=8, n_layers=1, n_heads=2), seed=1)]


@pytest.mark.parametrize("model", models(), ids=["mamba", "transformer"])
def test_seeded_sampling_is_deterministic(model):
    a = generate(model, TOK, "abc", 40, temperature=1.0, seed=7)
    b = generate(model, TOK, "abc", 40, temperature=1.0, seed=7)
    c = generate(model, TOK, "abc", 40, temperature=1.0, seed=8)
    assert a == b and a.startswith("abc") and len(a) == 43
    assert a != c
    assert set(a) <= set(TOK.chars)


@pytest.mark.parametrize("model", models(), ids=["mamba", "transformer"])
def test_greedy_follows_the_full_forward_argmax(model):
    text = generate(model, TOK, "ab", 10, temperature=0)
    ids = TOK.encode(text)
    logits = model(ids[None, :-1]).data[0]
    np.testing.assert_array_equal(logits[1:].argmax(-1), ids[2:])
    assert len(generate(model, TOK, "", 5, temperature=0)) == 5


def test_sample_next_top_k_and_distribution():
    rng = np.random.default_rng(0)
    logits = np.log(np.array([[0.1, 0.2, 0.3, 0.4]]))
    draws = np.array([sample_next(logits, rng)[0] for _ in range(20000)])
    freq = np.bincount(draws, minlength=4) / len(draws)
    np.testing.assert_allclose(freq, [0.1, 0.2, 0.3, 0.4], atol=0.015)
    top2 = {int(sample_next(logits, rng, top_k=2)[0]) for _ in range(500)}
    assert top2 == {2, 3}
    assert sample_next(logits, rng, temperature=0)[0] == 3
    cold = [int(sample_next(logits, rng, temperature=0.05)[0]) for _ in range(200)]
    assert cold.count(3) > 190
