import unittest
import numpy as np
from tinygrad import Tensor


class TestLLMMLAMath(unittest.TestCase):
  @staticmethod
  def _make_mla_block(seed:int=0):
    from tinygrad.apps.llm import MLATransformerBlock
    Tensor.manual_seed(seed)
    block = MLATransformerBlock(
      dim=16, hidden_dim=32, n_heads=2, norm_eps=1e-5, max_context=16, rope_theta=10000.0,
      q_lora_rank=8, kv_lora_rank=6, qk_nope_head_dim=4, qk_rope_head_dim=2, v_head_dim=3, num_experts=0
    )
    # Filled by state_dict in real runs; initialize here for deterministic finite math.
    Tensor.manual_seed(seed + 123)
    block.attn_k_b.weight = Tensor.randn(*block.attn_k_b.weight.shape)
    block.attn_v_b.weight = Tensor.randn(*block.attn_v_b.weight.shape)
    return block

  @staticmethod
  def _mla_attention_explicit(block, x: Tensor, start_pos: int):
    from tinygrad.apps.llm import apply_rope, precompute_freqs_cis
    h = block.attn_norm(x)
    B, T = h.shape[:2]
    q = block.attn_q_b(block.attn_q_a_norm(block.attn_q_a(h))).reshape(B, T, block.n_heads, block.q_head_dim).transpose(1, 2)
    kv_out = block.attn_kv_a_mqa(h)
    q_nope, q_pe = q.split([block.qk_nope_head_dim, block.qk_rope_head_dim], dim=-1)
    compressed_kv, k_pe = kv_out.split([block.kv_lora_rank, block.qk_rope_head_dim], dim=-1)

    freqs_cis = precompute_freqs_cis(block.qk_rope_head_dim, block.max_context, block.rope_theta)[start_pos:start_pos+T].half()
    q_pe = apply_rope(q_pe, freqs_cis, interleaved=True)
    k_pe = apply_rope(k_pe.reshape(B, T, 1, block.qk_rope_head_dim).transpose(1, 2), freqs_cis, interleaved=True)

    kv_norm = block.attn_kv_a_norm(compressed_kv).unsqueeze(1)
    k_nope = kv_norm.matmul(block.attn_k_b.weight)
    v_full = kv_norm.matmul(block.attn_v_b.weight.transpose(-1, -2))

    qk_nope = q_nope.matmul(k_nope.transpose(-2, -1))
    qk_pe = q_pe.matmul(k_pe.transpose(-2, -1))
    qk = (qk_nope + qk_pe) * block.attn_scale
    if T > 1:
      mask = Tensor.full((1, 1, T, start_pos + T), float("-inf"), dtype=x.dtype, device=x.device).triu(start_pos + 1)
      qk = qk + mask
    attn_val = qk.softmax(-1).matmul(v_full).transpose(1, 2).reshape(B, T, -1)
    return x + block.attn_output(attn_val)

  def test_mla_attention_reassociated_matches_explicit(self):
    # exercise multiple seeds and sequence lengths
    for seed, T in [(0, 3), (4, 2), (9, 4)]:
      block = self._make_mla_block(seed)
      Tensor.manual_seed(seed + 1000)
      x = Tensor.randn(2, T, 16)
      y_reassociated = block._attention(x, 0)
      y_explicit = self._mla_attention_explicit(block, x, 0)
      np.testing.assert_allclose(y_reassociated.numpy(), y_explicit.numpy(), atol=2e-3, rtol=2e-3)

  def test_mla_cache_prefill_decode_parity(self):
    # compare one-shot prefill vs token-by-token decode for multiple lengths
    for T in [2, 4, 6]:
      block_prefill = self._make_mla_block(10 + T)
      block_decode = self._make_mla_block(10 + T)
      Tensor.manual_seed(200 + T)
      x = Tensor.randn(1, T, 16)

      y_prefill = block_prefill._attention(x, 0)
      ys = [block_decode._attention(x[:, t:t+1, :], t) for t in range(T)]
      y_decode = ys[0].cat(*ys[1:], dim=1)
      np.testing.assert_allclose(y_prefill.numpy(), y_decode.numpy(), atol=2e-3, rtol=2e-3)

  def test_mla_start_pos_zero_resets_cache(self):
    block = self._make_mla_block(77)
    Tensor.manual_seed(778)
    x0 = Tensor.randn(1, 4, 16)
    y0 = block._attention(x0, 0).numpy()

    # pollute cache with decode calls
    _ = block._attention(Tensor.randn(1, 1, 16), 4)
    _ = block._attention(Tensor.randn(1, 1, 16), 5)

    # start_pos=0 must behave like fresh prefill
    block2 = self._make_mla_block(77)
    Tensor.manual_seed(778)
    x1 = Tensor.randn(1, 4, 16)
    y1 = block._attention(x1, 0).numpy()
    y2 = block2._attention(x1, 0).numpy()
    np.testing.assert_allclose(y0, y1, atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(y1, y2, atol=2e-3, rtol=2e-3)

  def test_mla_attention_outputs_are_finite(self):
    block = self._make_mla_block(55)
    Tensor.manual_seed(555)
    x = Tensor.randn(2, 5, 16)
    y = block._attention(x, 0).numpy()
    self.assertTrue(np.isfinite(y).all())


if __name__ == "__main__":
  unittest.main()
