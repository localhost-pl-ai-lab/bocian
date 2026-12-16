# τ²-bench po polsku

150 spraw w obsłudze klienta: sklep, linie lotnicze i telekomunikacja, po 50. Model rozmawia z symulowanym klientem i korzysta z narzędzi.

`pl/` to polska paczka językowa do [τ²-bench](https://github.com/sierra-research/tau2-bench). Klient mówi po polsku, a w danych są polskie nazwiska, adresy, miasta i ceny w złotych. Regulaminy i opisy zadań są po angielsku, tak jak w innych wersjach językowych τ²-bench. Dane zlokalizował model DeepSeek-V4.1-Flash, a poprawność bazy i zadań sprawdziły testy automatyczne.

## Uruchomienie

Potrzebujesz Pythona 3.12 lub 3.13, serwera z modelem i klucza OpenRouter. Symulator klienta i sędziowie są płatni. Uruchamiaj z głównego katalogu repozytorium:

```bash
git clone https://github.com/sierra-research/tau2-bench
git -C tau2-bench checkout d922290
cp -r testy/tau2/pl tau2-bench/data/tau2/multilingual/pl
python3 -m venv venv-tau2
venv-tau2/bin/pip install -e ./tau2-bench
venv-tau2/bin/tau2 languages validate pl

export OPENROUTER_API_KEY=...
for d in retail airline telecom; do
  venv-tau2/bin/python testy/tau2/tau2_openrouter.py run --domain $d --language pl \
    --agent-llm openai/bocian \
    --agent-llm-args '{"api_base": "http://127.0.0.1:30000/v1", "api_key": "EMPTY", "temperature": 0.0, "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}' \
    --user-llm openrouter/deepseek/deepseek-v4.1-flash-1017 \
    --max-concurrency 12 --save-to pl_${d}_bocian
done
```

Wyniki zapisują się w `tau2-bench/data/simulations`. Sprawa jest zaliczona przy nagrodzie 1. W 22 sprawach odpowiedź ocenia też model językowy: GPT-5.4 mini (sklep) lub GPT-5.5 (linie lotnicze). Nasz serwer miał 32 768 tokenów kontekstu.

Jedna próba na sprawę oznacza, że kolejny pomiar może się nieco różnić. Nasze werdykty: [`wyniki/tau2.csv`](../../wyniki/tau2.csv).

## Licencja

τ²-bench i polska paczka: MIT ([`LICENSE`](LICENSE)), Copyright (c) 2025 Sierra Research. Zmiany: lokalizacja na język polski. `agent_metrics.py` pochodzi z τ²-bench.

Dane służą do oceny modeli. Nie używaj ich do treningu.
