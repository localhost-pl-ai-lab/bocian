# Testy

Skrypty, którymi mierzyliśmy Bociana S 1.0 i modele do porównania. Działają z każdym serwerem z API zgodnym z OpenAI.
Wyniki wszystkich prób są w katalogu [`wyniki`](../wyniki), a opis metod w [raporcie](https://localhost.pl/raport).

| Katalog | Co mierzy | Czego potrzebujesz oprócz serwera |
|---|---|---|
| [`agent`](agent) | wybór narzędzia, argumenty, dopytywanie, JSON (60 zadań) | tylko Python |
| [`agent2`](agent2) | praca w wielu krokach na danych fikcyjnej firmy (47 zadań) | tylko Python |
| [`egzaminy`](egzaminy) | pytania z polskich egzaminów (LLMzSzŁ) | zbiór pytań z Hugging Face |
| [`jezyk`](jezyk) | 22 zadania językowe z Open PL LLM Leaderboard | SGLang i lm-evaluation-harness |
| [`when2call`](when2call) | kiedy użyć narzędzia, a kiedy dopytać lub odmówić | polska wersja danych¹, klucz OpenRouter |
| [`agentbench`](agentbench) | zadania w terminalu i bazie danych | polska wersja danych¹, Docker, AgentBench |
| [`bfcl`](bfcl) | wywołania funkcji, Berkeley po polsku (1040 zadań) | bfcl-eval 2025.12.17 |
| [`tau2`](tau2) | obsługa klienta, τ²-bench po polsku (150 spraw) | biblioteka tau2, klucz OpenRouter |

¹ Tych danych nie ma w repozytorium. Skrypt pokazuje sposób pomiaru i oceny.

Polecenia poniżej uruchamiaj z głównego katalogu repozytorium. Zakładają serwer SGLang z [głównego README](../README.md).
Dla llama.cpp użyj adresu `http://127.0.0.1:18080/v1`.

## Agent i Agent2

```bash
python3 testy/agent/run_agent_bench.py --base http://127.0.0.1:30000/v1 --model bocian \
  --extra '{"enable_thinking": false}' --out wyniki/nowe/agent.jsonl
python3 testy/agent2/run_loop_bench.py --base http://127.0.0.1:30000/v1 --model bocian \
  --extra '{"enable_thinking": false}' --out wyniki/nowe/agent2.jsonl
```

Temperatura 0, do 2048 tokenów na odpowiedź. Ocenia kod, bez modelu w roli sędziego.

Samą punktację sprawdzisz bez modelu:

```bash
python3 testy/agent2/selfcheck.py
python3 testy/agent/mock_server.py --port 18999 --mode oracle   # w osobnym terminalu
python3 testy/agent/run_agent_bench.py --base http://127.0.0.1:18999/v1 --model mock --out wyniki/nowe/mock.jsonl
```

Symulator odpowiada wzorcowo, więc wynik powinien wynosić 60/60.

## Egzaminy

```bash
mkdir -p data
curl -L -o data/llmzszl-test.jsonl \
  https://huggingface.co/datasets/amu-cai/llmzszl-dataset/resolve/main/llmzszl-test.jsonl
python3 testy/egzaminy/reason_eval.py --base http://127.0.0.1:30000/v1 --model bocian --tag bocian \
  --subset all --mode direct --extra '{"chat_template_kwargs": {"enable_thinking": false}}'
```

W raporcie są trzy pomiary: `--subset all --mode direct`, `--subset matura --mode cot` i `--subset math --mode cot`.
Dla llama.cpp dodaj `--conc 1`.

## Zadania językowe

Łatka `lm-eval-bocian.patch` dodaje obsługę SGLang, poprawia zadanie Belebele i definiuje grupę zadań bez EQ-Bench.

```bash
git clone https://github.com/speakleash/lm-evaluation-harness
git -C lm-evaluation-harness checkout 29a34b7
git -C lm-evaluation-harness apply ../testy/jezyk/lm-eval-bocian.patch
python3 -m venv venv
venv/bin/pip install -e lm-evaluation-harness "datasets==2.21.0" "fsspec<=2024.6.1" \
  transformers tiktoken sentencepiece openai
hf download localhost-pl/Bocian-35B-A3B --include "tokenizer-compat/*" --local-dir bocian-tokenizer

OPENAI_API_KEY=local HF_DATASETS_TRUST_REMOTE_CODE=1 venv/bin/lm_eval --model local-completions \
  --model_args model=bocian,base_url=http://127.0.0.1:30000/v1,tokenizer_backend=huggingface,max_length=16384,tokenizer=bocian-tokenizer/tokenizer-compat \
  --tasks polish_generate_few_noeq,polish_mc --num_fewshot 5 --batch_size 32 \
  --log_samples --output_path wyniki/nowe/jezyk
python3 testy/jezyk/lbscore.py wyniki/nowe/jezyk
```

`lbscore.py` liczy średnią według wzoru z Open PL LLM Leaderboard i wypisuje brakujące zadania.

## Berkeley i τ²-bench

Polskie dane są w repozytorium. Instrukcje: [`bfcl/README.md`](bfcl/README.md) i [`tau2/README.md`](tau2/README.md).

## Licencje

Nasze skrypty: Apache-2.0. Dane i `agent_metrics.py` w `tau2` pochodzą z [τ²-bench](https://github.com/sierra-research/tau2-bench) (MIT, `tau2/LICENSE`), a dane w `bfcl` z [BFCL](https://github.com/ShishirPatil/gorilla) (Apache-2.0, `bfcl/NOTICE.md`).
`jezyk/lm-eval-bocian.patch` zmienia [lm-evaluation-harness](https://github.com/speakleash/lm-evaluation-harness) i jest na jego licencji (MIT).
