#!/usr/bin/env python3
"""bfcl-eval 2025.12.17 CLI wrapper for an ALREADY RUNNING OpenAI-compatible server, FC mode via the tools API.

Registers one model id (env BFCL_REGISTRY, no '_' because eval_runner maps '_' -> '/') whose handler is the official
OpenAICompletionsHandler (chat.completions + `tools`, decode = tool_calls[].function.{name,arguments}) with four
small additions:
  * chat_template_kwargs from BFCL_CHAT_TEMPLATE_KWARGS (JSON) sent as extra_body (thinking off),
  * client timeout BFCL_REQ_TIMEOUT s (default 600) and BFCL_MAX_RETRIES (default 1) instead of 600 s x 3,
  * max_tokens BFCL_MAX_TOKENS (default 4096 = the cap bfcl's OSSHandler uses for locally served models),
  * the assistant turn is put back into the history as a plain dict {role, content, tool_calls} via the official
    _add_reasoning_content_if_available_FC (as the DeepSeek/Grok/Qwen handlers do) instead of the SDK object.
Everything else (prompts, tool conversion incl. '.'->'_' names, temperature 0.001, scorer) is stock bfcl-eval.
Env: OPENAI_BASE_URL, OPENAI_API_KEY, BFCL_SERVED_MODEL, BFCL_REGISTRY, BFCL_DISPLAY, BFCL_CHAT_TEMPLATE_KWARGS,
     BFCL_PROJECT_ROOT (result/ + score/ live there)..
Usage: bfcl_run.py generate --model REG --test-category multi_turn_base --num-threads 64
       bfcl_run.py evaluate --model REG --test-category multi_turn_base --partial-eval
"""
import json
import os
import sys


def register():
    reg = os.environ.get("BFCL_REGISTRY", "")
    if not reg:
        return
    assert "_" not in reg, "registry name must not contain '_'"
    served = os.environ.get("BFCL_SERVED_MODEL", "bfcl-model")
    ctk = json.loads(os.environ.get("BFCL_CHAT_TEMPLATE_KWARGS", "") or "{}")
    timeout = float(os.environ.get("BFCL_REQ_TIMEOUT", "600"))
    retries = int(os.environ.get("BFCL_MAX_RETRIES", "1"))
    max_tokens = int(os.environ.get("BFCL_MAX_TOKENS", "4096"))  # = bfcl's own cap for locally served (OSS) models

    from bfcl_eval.constants import model_config as mc
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler

    class ServedFCHandler(OpenAICompletionsHandler):
        def _build_client_kwargs(self):
            kw = super()._build_client_kwargs()
            kw["timeout"] = timeout
            kw["max_retries"] = retries
            return kw

        def generate_with_backoff(self, **kwargs):
            if ctk:
                eb = dict(kwargs.get("extra_body") or {})
                eb["chat_template_kwargs"] = ctk
                kwargs["extra_body"] = eb
            if max_tokens > 0:
                kwargs.setdefault("max_tokens", max_tokens)
            return super().generate_with_backoff(**kwargs)

        def _parse_query_response_FC(self, api_response):
            d = super()._parse_query_response_FC(api_response)
            self._add_reasoning_content_if_available_FC(api_response, d)
            if d.get("reasoning_content") is None:
                d.pop("reasoning_content", None)
            return d

    mc.MODEL_CONFIG_MAPPING[reg] = mc.ModelConfig(
        model_name=served,
        display_name=os.environ.get("BFCL_DISPLAY", reg),
        url="local OpenAI-compatible server (" + os.environ.get("OPENAI_BASE_URL", "") + ")",
        org="local",
        license="local",
        model_handler=ServedFCHandler,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=True,
    )


if __name__ == "__main__":
    register()
    import bfcl_eval
    print(f"[bfcl_run] bfcl_eval from {os.path.dirname(bfcl_eval.__file__)}; registry={os.environ.get('BFCL_REGISTRY')} "
          f"served={os.environ.get('BFCL_SERVED_MODEL')} base_url={os.environ.get('OPENAI_BASE_URL')} "
          f"ctk={os.environ.get('BFCL_CHAT_TEMPLATE_KWARGS')}", flush=True)
    from bfcl_eval.__main__ import cli
    sys.argv = ["bfcl"] + sys.argv[1:]
    cli()
