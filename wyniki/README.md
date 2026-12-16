# Wyniki

Werdykty z testów Bociana S 1.0, Bielika 11B v3.2 i bazowego Qwen4-35B-A3B. Te same pliki są na [localhost.pl/raport](https://localhost.pl/raport#kod).

```bash
python3 wyniki/sprawdz.py
```

Skrypt przelicza tabele z pojedynczych werdyktów i porównuje je z podanymi wynikami. Nie łączy się z żadnym modelem.

| Plik | Zawartość |
|---|---|
| `wyniki.csv`, `berkeley.csv` | tabele zbiorcze |
| `agent.csv`, `agent2*.csv` | Agent i Agent2, zadanie po zadaniu |
| `jezyk.csv` | 22 zadania językowe |
| `egzaminy.csv`, `odpowiedzi.csv` | pytania egzaminacyjne |
| `when2call.csv`, `bfcl*.csv`, `tau2.csv` | pozostałe testy |
| `deepseek.csv` | osobny pomiar bazowego DeepSeek-V4.1-Flash |
