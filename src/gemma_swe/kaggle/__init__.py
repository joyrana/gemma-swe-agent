"""Kaggle "Google – The Gemma 4 Developer Agent Competition" track.

* :mod:`~gemma_swe.kaggle.harness`    — scorer facts (models, tools, limits, task prompt)
* :mod:`~gemma_swe.kaggle.submission` — offline validation, model/adapter swaps, zip packaging
* :mod:`~gemma_swe.kaggle.tasks`      — ``tasks.jsonl`` records and ``snapshots/*.tgz`` reader
* :mod:`~gemma_swe.kaggle.patches`    — hunk parsing and diff → unique ``edit_file`` calls
* :mod:`~gemma_swe.kaggle.synth`      — reference patch → tool-calling SFT conversation
* :mod:`~gemma_swe.kaggle.atif`       — harness trajectories → SFT records (rejection sampling)
* :mod:`~gemma_swe.kaggle.render`     — chat-template rendering with assistant-only labels
* :mod:`~gemma_swe.kaggle.lora`       — LoRA target selection and vLLM-ready adapter configs
"""
