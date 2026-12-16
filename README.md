# Bocian

Bocian to polski model językowy do pracy z narzędziami, dostrojony z [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
W tym repozytorium są instrukcje uruchomienia i poprawka do llama.cpp. Wagi leżą na Hugging Face.

| Wagi | Format | Uruchomienie |
|---|---|---|
| [Bocian-35B-A3B](https://huggingface.co/localhost-pl/Bocian-35B-A3B) | NVFP4 (W4A4) | SGLang |
| [Bocian-35B-A3B-GGUF](https://huggingface.co/localhost-pl/Bocian-35B-A3B-GGUF) | GGUF, wariant s14 | llama.cpp z poprawką z tego repozytorium |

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
  bocian-s14-IQ3_S-HQ2.gguf bocian-s14-ple-Q4_0.gguf
```

## Licencja

Repozytorium i wagi: Apache-2.0. Poprawka `llama.cpp/nvfp4_act_sat.patch` jest na licencji llama.cpp (MIT).

*Bocian is a Polish model for tool use, fine-tuned from Qwen4-35B-A3B. This repository holds run instructions and the llama.cpp patch
required by the GGUF build. Weights are on Hugging Face.*
