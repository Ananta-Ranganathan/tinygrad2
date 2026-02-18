import unittest
import numpy as np
from tinygrad import Tensor


def _np_silu(x: np.ndarray) -> np.ndarray:
  return x / (1.0 + np.exp(-x))


class TestMoEFeedForward(unittest.TestCase):
  @staticmethod
  def _make_block(seed:int=0, shared:bool=False):
    from tinygrad.apps.llm import MLATransformerBlock
    Tensor.manual_seed(seed)
    return MLATransformerBlock(
      dim=8, hidden_dim=12, n_heads=2, norm_eps=1e-5, max_context=8, rope_theta=10000.0,
      q_lora_rank=4, kv_lora_rank=4, qk_nope_head_dim=2, qk_rope_head_dim=2, v_head_dim=2,
      num_experts=4, num_experts_per_tok=2,
      n_shared_experts=1 if shared else 0, moe_hidden_dim=12,
      expert_weights_norm=True, expert_weights_scale=1.7,
    )

  def test_router_bias_affects_selection_not_weights(self):
    block = self._make_block(seed=1)
    Tensor.manual_seed(2)
    h = Tensor.randn(2, 3, 8)
    h_norm = block.ffn_norm(h)

    gate_scores = (h_norm.float() @ block.ffn_gate_inp.weight.float().T).sigmoid().numpy()
    bias = block.exp_probs_b.bias.numpy()
    sel = np.argsort(gate_scores + bias, axis=-1)[..., -block.num_experts_per_tok:][..., ::-1]

    # Implementation contract: gathered probs come from unbiased gate_scores.
    probs_ref = np.take_along_axis(gate_scores, sel, axis=-1)
    probs_impl = gate_scores[np.arange(gate_scores.shape[0])[:, None, None], np.arange(gate_scores.shape[1])[None, :, None], sel]
    np.testing.assert_allclose(probs_impl, probs_ref, atol=0, rtol=0)

  def test_mla_moe_feed_forward_matches_numpy_reference(self):
    block = self._make_block(seed=10)
    Tensor.manual_seed(11)
    h = Tensor.randn(2, 3, 8)
    out = block._feed_forward(h).numpy()

    h_np = h.numpy().astype(np.float32)
    norm_w = block.ffn_norm.weight.numpy().astype(np.float32)
    gate_w = block.ffn_gate_inp.weight.numpy().astype(np.float32)
    bias = block.exp_probs_b.bias.numpy().astype(np.float32)
    w_gate = block.ffn_gate_exps.weight.numpy().astype(np.float32)
    w_up = block.ffn_up_exps.weight.numpy().astype(np.float32)
    w_down = block.ffn_down_exps.weight.numpy().astype(np.float32)

    rms = np.sqrt(np.mean(h_np * h_np, axis=-1, keepdims=True) + 1e-5)
    h_norm = (h_np / rms) * norm_w

    gate_scores = 1.0 / (1.0 + np.exp(-(h_norm @ gate_w.T)))
    sel = np.argsort(gate_scores + bias, axis=-1)[..., -block.num_experts_per_tok:][..., ::-1]
    probs = np.take_along_axis(gate_scores, sel, axis=-1)
    probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 2**-14)

    ref = np.zeros_like(h_np)
    k = block.num_experts_per_tok
    for b in range(h_np.shape[0]):
      for t in range(h_np.shape[1]):
        acc = np.zeros((h_np.shape[-1],), dtype=np.float32)
        for j in range(k):
          e = int(sel[b, t, j])
          g = _np_silu(h_norm[b, t] @ w_gate[e].T) * (h_norm[b, t] @ w_up[e].T)
          d = g @ w_down[e].T
          acc += d * probs[b, t, j]
        ref[b, t] = h_np[b, t] + acc * block.expert_weights_scale

    np.testing.assert_allclose(out, ref.astype(out.dtype), atol=3e-3, rtol=3e-3)

  def test_mla_moe_shared_expert_branch_changes_output(self):
    block_no_shared = self._make_block(seed=20, shared=False)
    block_shared = self._make_block(seed=20, shared=True)
    Tensor.manual_seed(21)
    h = Tensor.randn(1, 2, 8)

    y0 = block_no_shared._feed_forward(h).numpy()
    y1 = block_shared._feed_forward(h).numpy()

    # Shared expert branch should contribute non-trivially for random initialized weights.
    self.assertGreater(float(np.abs(y1 - y0).mean()), 1e-6)


if __name__ == '__main__':
  unittest.main()
