# NOTICE

BFCL-PLPL is a localized Polish adaptation of the **Berkeley Function Calling Leaderboard (BFCL)**
data (Gorilla project, UC Berkeley), repository https://github.com/ShishirPatil/gorilla,
directory `berkeley-function-call-leaderboard/bfcl_eval/data`, commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`
(identical data, backends and checker to the PyPI package bfcl-eval 2025.12.17; verified by md5).

The original work is licensed under the Apache License, Version 2.0 (see LICENSE in this directory).
Copyright of the original data and code remains with its authors.

Changes: the user turns, the human-language parts of the initial backend state (names, file and
directory names, file contents, messages, tweets, tickets) and the corresponding ground-truth
argument values were localized into Polish. Task IDs, function names and signatures, the backend
classes and the scoring code are unchanged.

Polish localization by Claude (Anthropic) for localhost.pl, with automatic consistency checks
(execution of the localized ground truth on the official BFCL backends, an oracle run of the
official multi-turn checker, and a per-task derivation map of every ground-truth value).

Intended for evaluation only, not for training.
