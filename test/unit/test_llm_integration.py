import os, unittest
import numpy as np
from tinygrad import Tensor, UOp


class TestLLMIntegration(unittest.TestCase):
  @staticmethod
  def _init_mla_empty_weights(model, seed:int=0):
    Tensor.manual_seed(seed)
    for blk in model.blk:
      if hasattr(blk, "attn_k_b"): blk.attn_k_b.weight = Tensor.randn(*blk.attn_k_b.weight.shape)
      if hasattr(blk, "attn_v_b"): blk.attn_v_b.weight = Tensor.randn(*blk.attn_v_b.weight.shape)

  def test_glm4_tokenizer_scaffold_ids(self):
    from tinygrad.apps.llm import SimpleTokenizer
    tok = SimpleTokenizer(
      normal_tokens={"Hi": 13041, "A": 65},
      special_tokens={
        "[gMASK]": 154822,
        "<sop>": 154824,
        "<|user|>\n": 154827,
        "<|assistant|>\n": 154828,
        "<think>\n": 154841,
        "</think>": 154842,
      },
      preset="glm4",
    )
    bos_id, eos_id = 154822, 154820

    # Mirrors current CLI/server scaffold logic in apps/llm.py.
    ids = [bos_id] + tok.encode("<sop>")
    ids += tok.role("user") + tok.encode("Hi") + tok.end_turn(eos_id)
    ids += tok.role("assistant") + tok.encode("<think>\n")
    self.assertEqual(ids, [154822, 154824, 154827, 13041, 154828, 154841])

  def test_glm4_role_and_end_turn_behavior(self):
    from tinygrad.apps.llm import SimpleTokenizer
    tok = SimpleTokenizer(
      normal_tokens={"A": 65},
      special_tokens={"<|user|>\n": 154827, "<|assistant|>\n": 154828},
      preset="glm4",
    )
    self.assertEqual(tok.role("user"), [154827])
    self.assertEqual(tok.role("assistant"), [154828])
    self.assertEqual(tok.end_turn(1234), [])

  def test_jit_nonjit_next_token_parity(self):
    from tinygrad.apps.llm import Transformer
    Tensor.manual_seed(1)
    m_ref = Transformer(num_blocks=2, dim=16, hidden_dim=32, n_heads=2, n_kv_heads=2, norm_eps=1e-5,
                        vocab_size=64, head_dim=8, rope_theta=10000.0, max_context=16)
    Tensor.manual_seed(1)
    m_jit = Transformer(num_blocks=2, dim=16, hidden_dim=32, n_heads=2, n_kv_heads=2, norm_eps=1e-5,
                        vocab_size=64, head_dim=8, rope_theta=10000.0, max_context=16)

    toks = Tensor([[3, 7, 11]], dtype="int32")
    _ = m_ref.forward(toks, 0)
    _ = m_jit.forward(toks, 0)

    saved = os.environ.get("JIT")
    os.environ["JIT"] = "0"
    a = int(m_ref(Tensor([[11]], dtype="int32"), 2).item())
    os.environ["JIT"] = "1"
    b = int(m_jit(Tensor([[11]], dtype="int32"), UOp.variable("sp", 1, 15).bind(2)).item())
    if saved is None: os.environ.pop("JIT", None)
    else: os.environ["JIT"] = saved

    self.assertEqual(a, b)

  def test_full_model_mla_prefill_decode_next_token_parity(self):
    from tinygrad.apps.llm import Transformer
    Tensor.manual_seed(7)
    m_prefill = Transformer(num_blocks=2, dim=16, hidden_dim=24, n_heads=2, n_kv_heads=2, norm_eps=1e-5,
                            vocab_size=64, head_dim=8, rope_theta=10000.0, max_context=16,
                            q_lora_rank=8, kv_lora_rank=6, qk_nope_head_dim=4, qk_rope_head_dim=2, v_head_dim=3)
    Tensor.manual_seed(7)
    m_decode = Transformer(num_blocks=2, dim=16, hidden_dim=24, n_heads=2, n_kv_heads=2, norm_eps=1e-5,
                           vocab_size=64, head_dim=8, rope_theta=10000.0, max_context=16,
                           q_lora_rank=8, kv_lora_rank=6, qk_nope_head_dim=4, qk_rope_head_dim=2, v_head_dim=3)
    self._init_mla_empty_weights(m_prefill, seed=700)
    self._init_mla_empty_weights(m_decode, seed=700)

    toks = Tensor([[3, 7, 11, 5]], dtype="int32")
    y_prefill = int(m_prefill.forward(toks, 0).item())

    # Build cache with first prefill then step token-by-token.
    _ = m_decode.forward(toks[:, :1], 0)
    for t in range(1, toks.shape[1]):
      y_last = int(m_decode.forward(toks[:, t:t+1], t).item())
    self.assertEqual(y_prefill, y_last)

  def test_full_model_mla_logits_are_finite(self):
    from tinygrad.apps.llm import Transformer
    Tensor.manual_seed(77)
    m = Transformer(num_blocks=2, dim=16, hidden_dim=24, n_heads=2, n_kv_heads=2, norm_eps=1e-5,
                    vocab_size=64, head_dim=8, rope_theta=10000.0, max_context=16,
                    q_lora_rank=8, kv_lora_rank=6, qk_nope_head_dim=4, qk_rope_head_dim=2, v_head_dim=3)
    self._init_mla_empty_weights(m, seed=770)
    toks = Tensor([[1, 2, 3, 4]], dtype="int32")
    x = m.token_embd(toks)
    for blk in m.blk:
      x = blk(x, 0)
    logits = m.output(m.output_norm(x))[:, -1, :].numpy()
    self.assertTrue(np.isfinite(logits).all())


if __name__ == "__main__":
  unittest.main()
