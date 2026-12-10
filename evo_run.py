"""openevolve-run launcher. Current Claude models reject `temperature`/`top_p`
(HTTP 400), but OpenEvolve 0.4.1 always sends `temperature`; drop both keys."""
import sys
from openevolve.llm import openai as _oa
from openevolve.cli import main

_orig = _oa.OpenAILLM._call_api


async def _call_api(self, params):
    params = {k: v for k, v in params.items() if k not in ("temperature", "top_p")}
    return await _orig(self, params)


_oa.OpenAILLM._call_api = _call_api
sys.exit(main())
