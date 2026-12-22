<!-- agents-md:begin overview -->

# dxgpt_testing

> 🧪 DxGPT testing: evaluation of DxGPT across closed and open AI models for common and rare diseases

- Repository: `foundation29org/dxgpt_testing`
- Main language: Jupyter Notebook
- Topics: `benchmark`, `dxgpt`, `evaluation`, `foundation29`, `jupyter-notebook`, `llm`, `rare-diseases`
- Default branch: `main` (protected: changes only through pull requests)

<!-- agents-md:end overview -->

## Project overview

TODO(agent): in three to six bullets, explain what this project does, who uses it, and which other repositories, APIs or Azure services it talks to. Use the README and the code, not guesses.

<!-- agents-md:begin commands -->

## Setup, build and test commands

These commands are the ones CI runs on every pull request, so they are known to work in a clean environment. Run them before opening a pull request.

### Python

Verified by CI: `.github/workflows/ci.yml` → job `python`.

- Runtime: Python 3.12
- Install dependencies: `pip install -r requirements.txt`
- Syntax check: `python -m compileall -q .`

CI does not run automated tests for this repository yet.

<!-- agents-md:end commands -->

## Project structure and entry points

TODO(agent): list the entry points (for example `src/main.ts`, `server.js`, `app.py`), the main folders and what lives in each, and the files that are most often changed.

## Running locally

TODO(agent): explain how to start the project on a developer machine, which environment variables or config files it needs (names only, never values) and which external services must be reachable.

## Code style and conventions

TODO(agent): note the conventions that the code follows and a linter does not enforce: naming, folder layout, state management, error handling, translations.

## Testing instructions

TODO(agent): explain how to add and run tests for a change, and what to check by hand when there are no automated tests.

<!-- agents-md:begin common -->

## Working agreement (GitHub Flow)

Every change follows the same flow, whether a person or an agent makes it, locally or in the cloud.

1. **Start from an issue.** If the task has no issue yet, create one with one of the organization's issue templates and fill in every section. Do not open blank issues.
   - Pick the template that fits: 🐛 Bug, 🚀 New feature, ✨ Enhancement, 🛠️ Technical task, 🗺️ Epic or 🔬 Spike.
   - With the GitHub CLI: `gh issue create --template "<template name>" --project "Sprints Foundation 29"`.
   - Every issue must be in the project [Sprints Foundation 29](https://github.com/orgs/foundation29org/projects/1). Issues created from the templates in the web UI are added automatically; issues created with the CLI or the API are not, so pass `--project`.
2. **Create a branch** from the default branch: `<type>/<issue-number>-<short-description>`, for example `fix/123-login-timeout`. Never commit to the default branch: it is protected and only accepts pull requests.
3. **Commit in small steps** with [Conventional Commits](https://www.conventionalcommits.org/) messages: `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`.
4. **Open a pull request** that links the issue with `Closes #<number>`. Describe what changed and how you verified it. If the change touches the user interface, add before and after screenshots.
5. **Watch the checks.** Run `gh pr checks --watch`. If a check fails, read the log (`gh run view <run-id> --log-failed`), fix the cause, push again and repeat until every check is green. The work is not done while a check is red.
6. **Do not merge your own pull request** unless a person asks you to. A person reviews and merges.

## Security considerations

- Never commit secrets, tokens, connection strings or real environment files. Only `*.sample` files with fake values are committed; real values live in GitHub environments, Azure Key Vault or local files listed in `.gitignore`.
- Do not add a dependency unless the task needs it. Dependabot keeps dependencies up to date through pull requests.
- Code scanning, secret scanning and Dependabot alerts are enabled. Fix alerts through the same flow: issue, branch, pull request.

## Keeping this file up to date

This file has two kinds of content:

- **Blocks between `agents-md:begin` and `agents-md:end` markers** are generated from the repository settings and its CI workflow by [foundation29org/.github](https://github.com/foundation29org/.github). Do not edit them here: change the CI workflow or the template, and the next sync updates them.
- **Sections marked `TODO(agent)`** are for whoever works on this repository next. If you are an AI agent and you find a `TODO(agent)` marker, explore the code, replace the marker with what you found, keep it short and factual, and include the change in your pull request. Do not invent anything you have not checked in the code.

<!-- agents-md:end common -->
