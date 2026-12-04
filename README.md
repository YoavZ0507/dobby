# Dobby

**A coding assistant for your terminal.** Dobby finds the relevant code, previews edits for approval, and runs tests in Docker. You can inspect an applied change or undo the last run in a workspace.

![Dobby's ASCII portrait on the terminal welcome screen](docs/dobby-ascii-portrait.png)

## Quick start

Use Python 3.10 or later with [uv](https://docs.astral.sh/uv/), Git, and [ripgrep](https://github.com/BurntSushi/ripgrep). For isolated tests, start Docker and make the `python:3.12-slim` image available locally. For semantic search, start Ollama and run `ollama pull embeddinggemma-2:270m`.

Create a local `.env` file in the repository root and set `OPENROUTER_API_KEY` to your OpenRouter key. Set `RESPAN_API_KEY` there if you want traces.

```sh
uv sync
uv run --env-file .env dobby
```

Type **`/code`** at the opening prompt. Choose your workspace, OpenRouter model, and optional test directory. At **`Code >`**, describe what you want in plain English, such as `Find where the default page size is set and change it to 25.` You can also start with `/code` followed by your request on the same line.

Use `/settings` to change the workspace or model, `/docs` to return to document search, or `/exit` to quit.

## What Dobby can do

| Task | What you get |
| --- | --- |
| **Find relevant code** | List files, search with ripgrep, or search Python functions by meaning using local embeddings. Open an entire file or a specific line range. |
| **Make an edit** | Preview a new file, a full replacement, or a Git unified diff in code chat. Approve the change in the terminal. Dobby checks the version it read before replacing an existing file. |
| **Verify a change** | Run a configured suite or a selected Python `unittest` file in an isolated Docker container with networking disabled. Dobby receives the failure output and can retry the fix. |
| **Review or undo a run** | Use `/changes` to see the applied diff and `/undo` to restore the last editing run after confirmation. Dobby checks for edits made since that run before restoring files. |
| **Inspect a run** | See the model call count, stop reason, elapsed time, and reported usage. Enable Respan to trace model calls and tool responses. |
| **Find documents** | Search configured folders for PDF, Markdown, or plain text files and follow links to matching results. The document chat is experimental. |

## Run from a single command

```sh
uv run --env-file .env dobby \
  --model 'nvidia/nemotron-3.5-lightning:free' \
  --workspace /path/to/project \
  --edit-mode diff \
  --test-suite /path/to/checks \
  --show-changes \
  'Find where the default page size is set and change it to 25.'
```

Put the test suite outside the editable workspace and name its entry files `*_suite.py`. To reverse the latest editing run independently of chat, use `uv run dobby undo --workspace /path/to/project`.

## Read a GitHub issue through MCP

Create a [fine-grained GitHub personal access token](https://github.com/settings/personal-access-tokens/new) for the repository, with **Issues** set to **Read-only**. Create `.dobby-mcp.json` inside the local workspace with the GitHub repository name.

```json
{"repository": "OWNER/REPO"}
```

From any directory in zsh, set the two paths and load the token without echoing it. The example loads the OpenRouter key from Dobby's existing `.env` file.

```zsh
DOBBY_REPO="$HOME/Desktop/AI_sys_prog/proj2_ex1"
DOBBY_WORKSPACE="/absolute/path/to/local/project"
read -rs 'GITHUB_MCP_TOKEN?GitHub token: '
printf '\n'
export GITHUB_MCP_TOKEN

uv run --project "$DOBBY_REPO" --env-file "$DOBBY_REPO/.env" dobby \
  --model 'nvidia/nemotron-3.5-lightning:free' \
  --workspace "$DOBBY_WORKSPACE" --mcp-config .dobby-mcp.json --edit-mode diff \
  'Read GitHub issue #42 and summarize it.'
```

Use an issue number that exists in the configured repository. Dobby connects to the [hosted GitHub MCP server](https://github.com/github/github-mcp-server/blob/main/docs/remote-server.md) and sends issue content to the selected model through OpenRouter. For a fix, ask Dobby to read the issue and propose a local diff for approval.

## Project layout

| Path | Purpose |
| --- | --- |
| [`coding_assistant/cli.py`](coding_assistant/cli.py) | Terminal interface, code chat, approvals, and run reports |
| [`coding_assistant/harness.py`](coding_assistant/harness.py) | Model requests, tool dispatch, and test feedback |
| [`coding_assistant/workspace.py`](coding_assistant/workspace.py) | Workspace file access, version checks, and patch application |
| [`coding_assistant/suite_runner.py`](coding_assistant/suite_runner.py) | Docker-based test execution |
| [`tests/`](tests/) | Automated checks with simulated model responses |

```sh
uv run --with pytest pytest -q
```

<details>
<summary>CLI behavior tracker</summary>

### Open decisions

The CLI currently accepts these inputs. The proposed rules are pending decisions.

| Input | Current behavior | Proposed rule |
| --- | --- | --- |
| Explicitly empty workspace (`--workspace ""`) | Uses the current directory. | Reject the empty value and tell the user to omit the flag to use the current directory. |
| Repeated model flag (`--model first --model second`) | Uses the last model ID. | Reject the duplicate and ask for one model ID. |
| Abbreviated model flag (`--mod example-model`) | Treats `--mod` as `--model`. | Require the full flag name. |

### Inputs already rejected

Each case below is covered by an automated test. The CLI prints an error and exits with code `2` before making a model request.

| Input | Error |
| --- | --- |
| Missing `--model` on a direct request without `--replay` | A model or replay must be selected. |
| Missing prompt | The prompt is required. |
| Whitespace-only model ID | The model ID must be non-empty. |
| Whitespace-only prompt | The prompt must be non-empty. |
| Workspace path points to a missing location or a file | The workspace must be an existing directory. |
| Misspelled flag such as `--modle` | The argument is unrecognized. |
| `--workspace` at the end of the command with no value | The option requires a path. |
| Multiword prompt passed as separate arguments | The extra arguments are unrecognized. Quote the prompt to pass it as one argument. |

The tests cover the current behavior of the open cases as well as the rejected inputs. Update the corresponding test when an open decision is implemented. [CLI tests](tests/test_cli.py)

</details>
