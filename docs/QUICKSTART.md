# LIF-Memory Quickstart

This guide is for a new machine or a new contributor who wants to run the web app quickly.

## 1. Clone

```powershell
git clone https://github.com/1150258377/lif-memory.git
cd lif-memory
```

If you need the packaged snapshot branch:

```powershell
git clone -b backup/lif-memory-full-20260709 --single-branch https://github.com/1150258377/lif-memory.git
cd lif-memory
```

## 2. Create an optional virtual environment

The core app uses only the Python standard library, but a virtual environment keeps future optional packages isolated.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 3. Prepare an Obsidian vault

LIF-Memory reads Markdown files from an Obsidian vault or any folder containing `.md` files.

Do not use this placeholder literally:

```text
C:\path\to\your\obsidian-vault
```

Use your real vault path.

## 4. Configure an LLM key

You can configure the API key inside the web UI after startup.

For file-based setup, copy the template:

```powershell
Copy-Item config\llm.local.example.json config\llm.local.json
notepad config\llm.local.json
```

`config/llm.local.json` is ignored by Git and must not be committed.

You can also use environment variables such as:

```powershell
$env:DEEPSEEK_API_KEY="your-key"
```

## 5. Run the web app

Windows PowerShell:

```powershell
.\scripts\run_web.ps1 -Vault "C:\path\to\your\obsidian-vault"
```

Windows CMD:

```bat
scripts\run_web.bat "C:\path\to\your\obsidian-vault"
```

macOS/Linux:

```bash
bash scripts/run_web.sh "/path/to/your/obsidian-vault"
```

Then open:

```text
http://127.0.0.1:7860
```

## 6. What gets written locally

The app writes derived local state into the vault:

```text
lif_field_state.json
lif_field_params.json
lif_sessions.json
lif_conclusions.json
lif_domain_state.json
lif_embedding_cache.json
LIF-Memory-进化日志.md
```

These files may contain private note-derived data and are ignored by Git.

## 7. Verify

Run tests:

```powershell
python -m unittest discover -s tests
```

Run a direct field query:

```powershell
python continuous_problem_field.py --vault "C:\path\to\your\obsidian-vault" --query "What is active now?" --all-notes --top-k 8
```

## Troubleshooting

If the web app keeps using the wrong vault, stop the old service and restart it with the real path.

On Windows, check the port:

```powershell
Get-NetTCPConnection -LocalPort 7860 -State Listen
```

If date-specific questions return old conclusions, use a direct request:

```text
Strictly read 2026-07-09. Do not use historical conclusions.
```

The web app has a date-read mode for `YYYY-MM-DD`, `7月9号`, `today`, `yesterday`, and similar queries.
