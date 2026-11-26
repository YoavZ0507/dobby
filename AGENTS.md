# Project rules

- Work only on the step I request. Use the assignment's current milestone to guide implementation.
- Stay in this repository. Do not read other projects unless I explicitly provide a reference.
- Use `uv run` for Python commands.
- Preserve existing test coverage. Do not change tests to hide a bug.
- Do not read `.env` or make live model API calls while developing or verifying changes. Use a stubbed model client for automated checks. The CLI still needs to support live model calls for the demo.
- for each function rwigt a two lines docstring that explains what it does

## Project structure

- Keep the Python CLI and harness in a separate directory from the demo program, in the same repository.
- The CLI handles model selection, user input and terminal output. The harness handles model requests, tool calls and test execution.
- Resolve file paths before access and reject paths outside the selected workspace. Run tests through the harness's test runner with the workspace as its working directory.
- Keep using the same demo program as it grows across milestones.


## Verification

After a Python code change, run the following once the project has tests and linting configured.

```sh
uv run pytest
uv run ruff check .
```

Report which checks ran and flag anything that still requires a live demo.

## Response style

Keep replies short and clear. Use the language I ask for. When using a skill, follow its requested answer format.

## Code reviews

Review only the requested code and explain any problem you find.
