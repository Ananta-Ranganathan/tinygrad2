import os, unittest
from tinygrad import Tensor


@unittest.skipUnless(os.getenv("RUN_GLM_FIXED_IDS") == "1", "set RUN_GLM_FIXED_IDS=1 to run live fixed-ids GLM test")
class TestGLMFixedIDs(unittest.TestCase):
  @staticmethod
  def _periodic_match_ratio(seq: list[int], period: int) -> float:
    if len(seq) <= period: return 0.0
    n = len(seq) - period
    return sum(1 for i in range(n) if seq[i] == seq[i+period]) / n

  @classmethod
  def _is_degenerate(cls, out: list[int]) -> bool:
    if len(out) < 12: return True
    if len(set(out)) < 6: return True
    return max(cls._periodic_match_ratio(out, p) for p in (1, 2, 3, 4)) >= 0.80

  def _run(self, model, tok, ids: list[int], stop_tokens:set[int], max_new:int=24) -> list[int]:
    start_pos = max(len(ids) - 1, 0)
    out: list[int] = []
    ids_mut = list(ids)
    for tid in model.generate(ids_mut, start_pos):
      if tid in stop_tokens: break
      out.append(tid)
      if len(out) >= max_new: break
    return out

  def test_fixed_ids_vs_template_ids(self):
    from tinygrad.apps.llm import Transformer, SimpleTokenizer, build_chat_prompt_ids, models

    gguf = os.getenv("GLM_GGUF", models["g"])
    gguf_tensor = Tensor.from_url(gguf) if gguf.startswith(("http://", "https://")) else Tensor(gguf)
    model, kv = Transformer.from_gguf(gguf_tensor, max_context=256)
    tok = SimpleTokenizer.from_gguf_kv(kv)
    bos_id = kv.get("tokenizer.ggml.bos_token_id") if kv.get("tokenizer.ggml.add_bos_token", True) else None
    eos_id = kv["tokenizer.ggml.eos_token_id"]
    stop_tokens = {eos_id} | ({tok.encode("<|user|>")[0]} if tok.preset == "glm4" else set())

    # Template-built IDs (current codepath)
    templ_ids = build_chat_prompt_ids(tok, [{"role":"user", "content":"Hi"}], bos_id, eos_id,
                                      add_generation_prompt=True, enable_thinking=True)

    # Fixed IDs (from observed GLM control-token sequence in logs)
    # [gMASK], <sop>, <|user|>, "Hi", <|assistant|>, <think>
    fixed_ids = [154822, 154824, 154827, 13041, 154828, 154841]

    out_templ = self._run(model, tok, templ_ids, stop_tokens)
    out_fixed = self._run(model, tok, fixed_ids, stop_tokens)

    print("glm_fixed_ids.template_ids", templ_ids)
    print("glm_fixed_ids.fixed_ids", fixed_ids)
    print("glm_fixed_ids.template_out_ids", out_templ)
    print("glm_fixed_ids.template_out_text", tok.decode(out_templ))
    print("glm_fixed_ids.fixed_out_ids", out_fixed)
    print("glm_fixed_ids.fixed_out_text", tok.decode(out_fixed))

    deg_templ = self._is_degenerate(out_templ)
    deg_fixed = self._is_degenerate(out_fixed)
    print("glm_fixed_ids.degenerate", {"template": deg_templ, "fixed": deg_fixed})

    # Attribution:
    # - both degenerate => implementation/loader/cache likely
    # - template only degenerate => scaffolding likely
    if deg_templ and deg_fixed:
      self.fail("both template-built and fixed-ID prompts degenerate -> likely implementation issue")


if __name__ == "__main__":
  unittest.main()
