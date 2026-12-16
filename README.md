# Bocian

**Bocian S 1.0** to polski model językowy do pracy z narzędziami, dostrojony z [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
W tym repozytorium są instrukcje uruchomienia, poprawka do llama.cpp i nasze testy agentów. Wagi leżą na Hugging Face.

| Wagi | Format | Uruchomienie |
|---|---|---|
| [Bocian-35B-A3B](https://huggingface.co/localhost-pl/Bocian-35B-A3B) | NVFP4 (W4A4) | SGLang |
| [Bocian-35B-A3B-GGUF](https://huggingface.co/localhost-pl/Bocian-35B-A3B-GGUF) | GGUF, IQ3_S | llama.cpp z poprawką z tego repozytorium |

Wyniki i metodologia: [localhost.pl/raport](https://localhost.pl/raport). Symulator agenta: [localhost.pl/agent](https://localhost.pl/agent).

## SGLang

```bash
python3 -m sglang.launch_server \
  --model-path localhost-pl/Bocian-35B-A3B \
  --served-model-name bocian \
  --trust-remote-code \
  --context-length 32768 \
  --tool-call-parser qwen4 \
  --mem-fraction-static 0.8
```

## llama.cpp

Bocian był trenowany z kwantyzacją aktywacji NVFP4 (W4A4). Czysty llama.cpp nie przycina aktywacji i model pisze wtedy zepsuty tekst.
Poprawka `llama.cpp/nvfp4_act_sat.patch` dodaje to przycinanie.

```bash
git clone https://github.com/localhost-pl-ai-lab/bocian
git clone https://github.com/ggml-org/llama.cpp llama.cpp-src
cd llama.cpp-src
git checkout c873d177e1
git apply ../bocian/llama.cpp/nvfp4_act_sat.patch
cmake -B build && cmake --build build -j
cd ..

LLAMA=llama.cpp-src/build/bin sh bocian/llama.cpp/run_bocian.sh \
  Bocian-S-1.0-IQ3_S.gguf Bocian-S-1.0-ple-Q4_0.gguf
```

## Testy agentów

Dwa polskie zestawy z oceną zapisaną w kodzie, bez modelu w roli sędziego. Wystarczy Python 3 i serwer z API zgodnym z OpenAI.

| Zestaw | Co sprawdza | Zadania |
|---|---|---|
| `testy/agent` | wybór narzędzia, argumenty, dopytywanie, odpowiedzi w JSON | 60 |
| `testy/agent2` | praca w wielu krokach na fikcyjnych danych firmy | 47 |

```bash
python3 testy/agent/run_agent_bench.py --base http://127.0.0.1:30000/v1 --model bocian \
  --extra '{"enable_thinking": false}' --out wyniki/agent.jsonl
python3 testy/agent2/run_loop_bench.py --base http://127.0.0.1:30000/v1 --model bocian \
  --extra '{"enable_thinking": false}' --out wyniki/agent2.jsonl
```

Nasze wyniki i opis zadań: [localhost.pl/raport](https://localhost.pl/raport).

## Licencja

Repozytorium i wagi: Apache-2.0. Poprawka `llama.cpp/nvfp4_act_sat.patch` jest na licencji llama.cpp (MIT).

*Bocian is a Polish model for tool use, fine-tuned from Qwen4-35B-A3B. This repository holds run instructions and the llama.cpp patch
required by the GGUF build. Weights are on Hugging Face.*
