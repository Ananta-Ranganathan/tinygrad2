import os, unittest
from tinygrad import Tensor


def _build_glm_prompt_ids(tok, bos_id:int|None, eos_id:int, text:str) -> list[int]:
  ids: list[int] = [bos_id] if bos_id is not None else []
  if tok.preset == 'glm4': ids += tok.encode('<sop>')
  ids += tok.role('user') + tok.encode(text) + tok.end_turn(eos_id) + tok.role('assistant')
  if tok.preset == 'glm4': ids += tok.encode('<think>\n')
  return ids


@unittest.skipUnless(os.getenv('RUN_GLM_REFERENCE_COMPARE') == '1', 'set RUN_GLM_REFERENCE_COMPARE=1 to run')
class TestGLMReferenceRegression(unittest.TestCase):
  def test_greedy_ids_match_llamacpp_golden(self):
    from tinygrad.apps.llm import Transformer, SimpleTokenizer, models

    gguf = os.getenv('GLM_GGUF', models['glm-4.7-flash:30B'])
    gguf_tensor = Tensor.from_url(gguf) if gguf.startswith(('http://', 'https://')) else Tensor(gguf)
    model, kv = Transformer.from_gguf(gguf_tensor, max_context=256)
    tok = SimpleTokenizer.from_gguf_kv(kv)
    bos_id = kv.get('tokenizer.ggml.bos_token_id') if kv.get('tokenizer.ggml.add_bos_token', True) else None
    eos_id = kv['tokenizer.ggml.eos_token_id']

    prompt_text = os.getenv('GLM_REF_PROMPT', 'Hi')
    steps = int(os.getenv('GLM_REF_STEPS', '8'))
    prompt_ids = _build_glm_prompt_ids(tok, bos_id, eos_id, prompt_text)

    # Default golden captured from llama.cpp for this exact prompt scaffold.
    default_golden = '13041,1052,0,2585,646,358,7789,498'
    golden = [int(x) for x in os.getenv('GLM_REF_GOLDEN_IDS', default_golden).split(',') if x.strip()]
    self.assertGreaterEqual(len(golden), steps, f'golden must contain >= {steps} ids')

    ids = list(prompt_ids)
    out: list[int] = []
    for _ in range(steps):
      nxt = int(model(Tensor([ids], dtype='int32'), 0).item())
      out.append(nxt)
      ids.append(nxt)

    print('glm_ref.prompt_ids', prompt_ids)
    print('glm_ref.tinygrad_ids', out)
    print('glm_ref.tinygrad_text', tok.decode(out))
    print('glm_ref.golden_ids', golden[:steps])

    # Strong parity criterion: exact prefix match against reference implementation.
    self.assertEqual(out, golden[:steps], f'tinygrad ids diverge from llama.cpp golden. tinygrad={out} golden={golden[:steps]}')


if __name__ == '__main__':
  unittest.main()
