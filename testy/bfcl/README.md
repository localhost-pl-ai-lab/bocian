# Berkeley Function Calling Leaderboard po polsku

1040 zadań z czterech kategorii BFCL v4: `simple_python` (400), `multiple` (200), `irrelevance` (240) i `multi_turn_base` (200).

To lokalizacja, a nie dosłowne tłumaczenie. W poleceniach są polskie imiona w odmianie, miasta, daty, kwoty i nazwy plików. Identyfikatory zadań, funkcje i sposób oceny są takie same jak w oryginale. Wynik nie obejmuje całego BFCL.

## Uruchomienie

Uruchamiaj z głównego katalogu repozytorium. Serwer Bociana powinien mieć 65 536 tokenów kontekstu (`--context-length 65536`).

```bash
python3 -m venv venv-bfcl
venv-bfcl/bin/pip install "bfcl-eval==2025.12.17" soundfile
DANE=$(venv-bfcl/bin/python -c "import bfcl_eval, os; print(os.path.dirname(bfcl_eval.__file__) + '/data')")
cp -r testy/bfcl/data/* "$DANE"/

export OPENAI_BASE_URL=http://127.0.0.1:30000/v1 OPENAI_API_KEY=EMPTY
export BFCL_REGISTRY=bocian BFCL_SERVED_MODEL=bocian BFCL_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'
export BFCL_PROJECT_ROOT=$PWD/wyniki/nowe/bfcl
mkdir -p "$BFCL_PROJECT_ROOT"
for k in simple_python multiple irrelevance multi_turn_base; do
  venv-bfcl/bin/python testy/bfcl/bfcl_run.py generate --model bocian --test-category $k --num-threads 64
  venv-bfcl/bin/python testy/bfcl/bfcl_run.py evaluate --model bocian --test-category $k
done
```

Polskie pliki zastępują angielskie w osobnym środowisku `venv-bfcl`. Wyniki są w `wyniki/nowe/bfcl/score`.
`bfcl.py` zbiera werdykty trzech modeli do jednej tabeli. Nasze werdykty: [`wyniki/bfcl.csv`](../../wyniki/bfcl.csv), a sumy kontrolne danych: [`wyniki/bfcl-pomiary.csv`](../../wyniki/bfcl-pomiary.csv).

## Licencja

Apache-2.0 ([`LICENSE`](LICENSE)). Dane pochodzą z projektu Gorilla, UC Berkeley. Opis zmian: [`NOTICE.md`](NOTICE.md).

Dane służą do oceny modeli. Nie używaj ich do treningu.
