# Bocian

**Bocian S 1.02** to polski model językowy do pracy z narzędziami, dostrojony z [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
W tym repozytorium są instrukcje uruchomienia, skrypty testów i wyniki. Wagi leżą na Hugging Face.

| Wagi | Format | Sprzęt | Uruchomienie |
|---|---|---|---|
| [Bocian-35B-A3B](https://huggingface.co/localhost-pl/Bocian-35B-A3B) | NVFP4 (W4A4) | serwer z kartą NVIDIA Blackwell | SGLang |
| [Bocian-35B-A3B-Basalt](https://huggingface.co/localhost-pl/Bocian-35B-A3B-Basalt) | `.basalt` | NVIDIA RTX 50xx / RTX PRO, Linux i Windows | Basalt |
| [Bocian-35B-A3B-GGUF](https://huggingface.co/localhost-pl/Bocian-35B-A3B-GGUF) | GGUF (IQ3_S-MTP albo Q8F) | Mac, PC, dowolna karta albo sam procesor | zwykły llama.cpp, LM Studio, PolyStrata |
| [Bocian-35B-A3B-MLX](https://huggingface.co/localhost-pl/Bocian-35B-A3B-MLX) | MLX | Mac z Apple Silicon | mlx-lm |

Od wersji 1.02 plik GGUF działa w zwykłym llama.cpp, bez poprawki. Szybkości na różnym sprzęcie, jakość po konwersji i architekturę opisuje [strona modelu na Hugging Face](https://huggingface.co/localhost-pl/Bocian-35B-A3B#wydajność--performance).

| Sprzęt | Program | tok/s (jedno zapytanie) |
|---|---|---|
| RTX PRO 6000 | Basalt, MTP | 384 |
| RTX PRO 6000 | PolyStrata, GGUF Q8F, MTP | 204 |
| RTX PRO 6000 | llama.cpp CUDA, GGUF, bez MTP | 172 |
| Mac mini M4 Pro 24 GB | LM Studio, Draft MTP | 62–72 |
| Mac mini M4 Pro 24 GB | llama.cpp, MTP (`run_bocian.sh`) | 61,7 |
| Mac mini M4 Pro 24 GB | MLX | 38–49 |

Wyniki i metodologia: [localhost.pl/raport](https://localhost.pl/raport). Symulator agenta: [localhost.pl/agent](https://localhost.pl/agent).

## SGLang

```bash
docker run --rm --gpus all --ipc=host -p 127.0.0.1:30000:30000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  lmsysorg/sglang:qwen4 \
  python3 -m sglang.launch_server \
  --model-path localhost-pl/Bocian-35B-A3B \
  --served-model-name bocian \
  --trust-remote-code \
  --context-length 32768 \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --mem-fraction-static 0.8 \
  --host 0.0.0.0 --port 30000
```

API zgodne z OpenAI działa pod `http://127.0.0.1:30000/v1`.

Model domyślnie myśli na poziomie `high`. Poziom wybierasz w zapytaniu: `"chat_template_kwargs": {"reasoning_effort": "low"}` (albo `"high"`, `"xhigh"`), a myślenie wyłączasz przez `"chat_template_kwargs": {"enable_thinking": false}`. Do zadań agentowych zalecamy włączone myślenie.

Poprzednie wersje są na Hugging Face pod tagami `v1.01` i `v1.0` (`--revision v1.01`).

## llama.cpp

```bash
git clone https://github.com/localhost-pl-ai-lab/bocian
git clone https://github.com/ggml-org/llama.cpp llama.cpp-src
cd llama.cpp-src
git checkout c873d177e1   # testowane też na e7cf044 (29.12.2026)
cmake -B build && cmake --build build -j   # karta NVIDIA: cmake -B build -DGGML_CUDA=ON
cd ..

hf download localhost-pl/Bocian-35B-A3B-GGUF --include "Bocian-S-1.02-IQ3_S-MTP-*" --local-dir .

LLAMA=llama.cpp-src/build/bin sh bocian/llama.cpp/run_bocian.sh
```

Model ma dwie części. Wskazujesz pierwszą, a llama.cpp sam wczyta drugą z tego samego katalogu. `run_bocian.sh` włącza MTP (2 tokeny naprzód) i ustawia pamięć tak, żeby model zmieścił się na Macu 24 GB (`--cache-ram 1024 -np 1`).

Myślenie jest domyślnie włączone. Jeśli odpowiedzi są za wolne, wyślij `"chat_template_kwargs": {"reasoning_effort": "low"}` albo uruchom serwer z `BOCIAN_THINK=off`.

```bash
# wersja bez myślenia
BOCIAN_THINK=off LLAMA=llama.cpp-src/build/bin sh bocian/llama.cpp/run_bocian.sh
# bez MTP
BOCIAN_SPEC=off LLAMA=llama.cpp-src/build/bin sh bocian/llama.cpp/run_bocian.sh
```

Wariant Q8F (warstwy gęste w Q8_0, plik o 0,7 GB większy) ma niższą perplexity i jest szybszy w PolyStracie na kartach NVIDIA. Na Macu 24 GB Q8F nie mieści się w pamięci GPU, więc tam używaj IQ3_S-MTP. Szczegóły: [Bocian-35B-A3B-GGUF](https://huggingface.co/localhost-pl/Bocian-35B-A3B-GGUF).

Poprawka `llama.cpp/nvfp4_act_sat.patch` jest potrzebna tylko do plików GGUF wersji 1.0 i 1.01 (tagi `v1.0` i `v1.01` repozytorium GGUF).

## Testy

W katalogu [`testy`](testy) są skrypty, którymi mierzyliśmy model, z instrukcjami. W [`wyniki`](wyniki) są werdykty z naszych prób i skrypt, który przelicza z nich tabele. Te wyniki dotyczą Bociana S 1.0 bez myślenia; polecenia poniżej je odtwarzają. Skrypty działają tak samo z 1.01 i 1.02.

Na początek wystarczą Python 3.11 i działający serwer:

```bash
python3 testy/agent/run_agent_bench.py --base http://127.0.0.1:30000/v1 --model bocian \
  --extra '{"enable_thinking": false}' --out wyniki/nowe/agent.jsonl
```

To 60 polskich poleceń z narzędziami. Ocenia kod, bez modelu w roli sędziego. Bez `--extra` model pracuje z myśleniem, które zalecamy do zadań agentowych. Dla llama.cpp użyj adresu `http://127.0.0.1:18080/v1`.

## Licencja

Repozytorium i wagi: Apache-2.0. Poprawka `llama.cpp/nvfp4_act_sat.patch` jest na licencji llama.cpp (MIT). Licencje testów opisuje [`testy/README.md`](testy/README.md#licencje).

*Bocian S 1.02 is a Polish model for tool use, fine-tuned from Qwen4-35B-A3B. This repository holds run instructions, test scripts and results; weights are on Hugging Face in four formats (NVFP4 for SGLang, Basalt, GGUF, MLX). Since 1.02 the GGUF runs on stock llama.cpp; the patch here is only for the 1.0 and 1.01 GGUF files.*
