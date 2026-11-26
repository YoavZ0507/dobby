# Codepilot CLI behavior tracker

## Open decisions

The CLI currently accepts these inputs. The proposed rules are pending decisions.

| Input | Current behavior | Proposed rule |
| --- | --- | --- |
| Explicitly empty workspace (`--workspace ""`) | Uses the current directory. | Reject the empty value and tell the user to omit the flag to use the current directory. |
| Repeated model flag (`--model first --model second`) | Uses the last model ID. | Reject the duplicate and ask for one model ID. |
| Abbreviated model flag (`--mod example-model`) | Treats `--mod` as `--model`. | Require the full flag name. |

## Inputs already rejected

Each case below is covered by an automated test. The CLI prints an error and exits with code `2` before making a model request.

| Input | Error |
| --- | --- |
| Missing `--model` | The model flag is required. |
| Missing prompt | The prompt is required. |
| Whitespace-only model ID | The model ID must be non-empty. |
| Whitespace-only prompt | The prompt must be non-empty. |
| Workspace path points to a missing location or a file | The workspace must be an existing directory. |
| Misspelled flag such as `--modle` | The argument is unrecognized. |
| `--workspace` at the end of the command with no value | The option requires a path. |
| Multiword prompt passed as separate arguments | The extra arguments are unrecognized. Quote the prompt to pass it as one argument. |

## Verification

The tests cover the current behavior of the open cases as well as the rejected inputs. Update the corresponding test when an open decision is implemented. [CLI tests](tests/test_cli.py)

```sh
uv run --no-project --no-env-file --no-cache --offline python -B -m unittest discover -s tests -v
```
