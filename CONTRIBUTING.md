# Contributing to LIF-Memory

LIF-Memory is a local-first Obsidian memory-field system. Contributions should preserve the project boundary:

```text
Obsidian notes stay private.
The repo stores code, docs, examples, and tests.
Derived local state stays out of Git.
```

## Setup

```powershell
git clone https://github.com/1150258377/lif-memory.git
cd lif-memory
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the web app:

```powershell
.\scripts\run_web.ps1 -Vault "C:\path\to\your\obsidian-vault"
```

Run tests:

```powershell
python -m unittest discover -s tests
```

## Privacy Rules

Do not commit:

```text
config/llm.local.json
config/embedding.local.json
lif_field_state.json
lif_field_params.json
lif_sessions.json
lif_conclusions.json
lif_domain_state.json
lif_embedding_cache.json
LIF-Memory-进化日志.md
private Obsidian notes
```

The `.gitignore` already excludes these files. Keep it that way.

## Architecture Rules

Follow the architecture in `docs/SYSTEM_ARCHITECTURE.md`.

Key boundaries:

```text
LIF controls triggering.
LLM explains and summarizes.
Feedback updates local state conservatively.
Date-specific requests should read the dated note directly before using semantic retrieval.
Historical conclusions must not override direct note evidence.
```

## Useful Entry Points

```text
lif_web_tuner.py              web app and main user workflow
continuous_problem_field.py   query-specific field reconstruction
lif_memory.py                 baseline LIF replay
lif_memory_stateful.py        persistent LIF replay
lif_field_learning.py         embedding, reward, and domain state
llm_adapter.py                OpenAI-compatible LLM calls
```

## Pull Request Checklist

Before publishing changes:

```text
1. Keep private vault data out of the diff.
2. Run python -m py_compile on changed Python files.
3. Run python -m unittest discover -s tests when logic changes.
4. Update docs if behavior or startup commands change.
5. Explain whether the change affects scanning, retrieval, LIF state, or LLM prompting.
```
