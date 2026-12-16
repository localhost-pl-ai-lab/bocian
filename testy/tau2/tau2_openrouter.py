"""τ²-bench (CLI tau2) z modelami pomocniczymi przez OpenRouter. Klucz: zmienna OPENROUTER_API_KEY.

Wywołania "openrouter/..." wysyłamy z data_collection=deny. Sędziów z τ²-bench (GPT-5.4 mini i GPT-5.5) kierujemy do
OpenRouter, więc osobny klucz OpenAI nie jest potrzebny. Argumenty są takie same jak w poleceniu tau2.
"""
import sys

import litellm
import tau2.utils.llm_utils as llm_utils

USER = "openrouter/deepseek/deepseek-v4.1-flash-1017"
JUDGES = {"gpt-5.4-mini-2026-03-17": "openrouter/openai/gpt-5.4-mini", "gpt-5.5": "openrouter/openai/gpt-5.5"}

litellm.register_model({USER: {
    "input_cost_per_token": 1.5e-07, "output_cost_per_token": 6e-07, "litellm_provider": "openrouter", "mode": "chat",
    "supports_function_calling": True, "supports_tool_choice": True, "max_input_tokens": 1048576, "max_output_tokens": 65536}})

_completion = llm_utils.completion
_bridge = llm_utils._openai_responses_bridge_model


def completion(*args, **kwargs):
    model = kwargs.get("model") or (args[0] if args else "")
    if isinstance(model, str) and model.startswith("openrouter/"):
        extra = dict(kwargs.pop("extra_body", None) or {})
        extra["provider"] = {**(extra.get("provider") or {}), "data_collection": "deny"}
        kwargs["extra_body"] = extra
    return _completion(*args, **kwargs)


llm_utils.completion = completion
llm_utils._openai_responses_bridge_model = lambda model: JUDGES.get(model) or _bridge(model)

if __name__ == "__main__":
    from tau2.cli import main

    sys.argv[0] = "tau2"
    sys.exit(main())
