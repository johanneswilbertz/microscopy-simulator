# Working on two computers (A ↔ B)

GitHub is the only source of truth. Each computer is a temporary workbench:
**push everything before you leave one, pull everything when you arrive at the other.**

---

## 1. One-time setup on a new computer

### Prerequisites
Install [Git for Windows](https://git-scm.com/download/win), Python **3.12+**
(use the same minor version on both machines), VS Code and the Claude Code extension.

### Clone
Use a plain local folder, **not** OneDrive or Dropbox (their file syncing interferes with Git).

```powershell
mkdir C:\Users\<you>\code
cd C:\Users\<you>\code
git clone https://github.com/johanneswilbertz/microscopy-simulator.git
cd microscopy-simulator
code .
```

The first `git push` opens a browser window to sign in to GitHub. You only do this once per machine.

Use the same Git identity on both machines:

```powershell
git config --global user.name "<your name>"
git config --global user.email "<your email>"
```

### Python environment
`.venv` is never synced. Each machine builds its own environment from `pyproject.toml`:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

`-e ".[dev]"` installs the engine in editable mode, plus `numpy`, `scipy`,
`pillow`, `marimo` and `anywidget`, and the dev tools `pytest` and `uv`.
If pytest passes on this machine, the two machines are equivalent.

In VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → pick `.venv`.

> Dependencies are not pinned to exact versions. If tests pass on one machine
> and fail on the other, compare `.venv\Scripts\python -m pip freeze` on both.

### What is and isn't synced

| Item | Synced via Git? |
|---|---|
| `CLAUDE.md`, `docs/`, `src/`, `tests/`, `app/`, `pyproject.toml` | ✅ yes |
| `.claude/settings.json` (shared Claude guardrails, see §3) | ✅ yes |
| `.vscode/settings.json`, `extensions.json`, `launch.json`, `tasks.json` | ✅ yes |
| `.venv/`, `.pytest_cache/`, `__pycache__/` | ❌ rebuilt per machine |
| `.claude/settings.local.json` (your personal "always allow" clicks) | ❌ per machine |
| `output/`, `site/`, `*.tif`, `*.npy` (simulation and build outputs) | ❌ per machine |
| Claude's memory and chat history (stored in your user profile) | ❌ per machine |

Check with:

```powershell
git status            # should end with "working tree clean"
git status --ignored  # lists ignored items (.venv, caches, outputs)
```

### Check that Claude sees the project rules
Open the Claude panel and ask: *"What are the project rules in CLAUDE.md?"*
Claude loads `CLAUDE.md` automatically when a session starts, in every
permission mode (including Plan mode).

---

## 2. Daily handoff routine

### 🔴 Leaving a computer

```powershell
git status                           # 1. What changed? Any stray files?
.venv\Scripts\python -m pytest       # 2. Still green?
git add <specific files>             # 3. Only what belongs in the project
git commit -m "Describe what you did"
git push                             # 4. New branch? use: git push -u origin <branch>
git status                           # 5. Must say "up to date" and "working tree clean"
```

- For scratch files, delete them, move them into `output/` (ignored), or add
  a pattern to `.gitignore`. Avoid a blind `git add .`.
- Step 5 is the safety check. If it doesn't say "clean" and "up to date",
  something is still stuck on this machine.

### 🟢 Arriving at a computer

```powershell
git status                      # 1. Must be clean BEFORE pulling
git fetch origin                # 2. Download news from GitHub (changes no files)
git branch -a                   # 3. See branches made on the other machine
git switch <branch>             # 4. The branch you were working on
git pull                        # 5. Bring it up to date
.venv\Scripts\python -m pytest  # 6. Confirm a green starting point
```

If `pyproject.toml` changed, rerun `pip install -e ".[dev]"`.

If a pull request was merged on GitHub since your last session, update `main`
and then start a new branch from it:

```powershell
git switch main
git pull
git switch -c feat/next-feature
```

### Avoiding conflicts and pushes to `main`
- Never edit the same branch on both machines without pushing in between.
- Before committing, run `git branch --show-current`. If it says `main`, stop
  and create a branch.
- **Recommended:** on GitHub → *Settings → Branches → Add branch protection
  rule* for `main` → tick *Require a pull request before merging*. GitHub
  will then reject direct pushes to `main` from any machine.

### 🟡 Stopping mid-feature
Use a **WIP commit, not a stash.** A stash only exists on the machine where
you made it, so the other computer can never see it.

```powershell
git add <files>
git commit -m "WIP: PSF slider half-done, tests failing"
git push
```

Continue on the other machine after pulling. WIP commits are harmless. If you
want a tidier history, ask Claude to combine them before you open the PR.

---

## 3. Claude Code on two machines

### Scope and approvals
- Always open VS Code *at the project folder* (`code .` inside `microscopy-simulator`).
- Choose a permission mode in the Claude panel. Plan mode only reads and
  proposes; the "ask before edits" mode prompts before each file change and command.
- `.claude/settings.json` is committed, so these guardrails apply on **both** machines:
  - **Blocked:** `git push origin main` and force pushes (`--force` / `-f`).
  - **Always asks first:** `git commit`, `git push`, `git merge`,
    `git rebase`, `git reset --hard`.

  These rules are a guardrail for Claude only; they don't affect commands you
  type yourself. GitHub branch protection (above) is the real safety net.
- Clicks such as "always allow" are saved in `.claude/settings.local.json`,
  which is not synced. Expect a few extra prompts on a fresh machine.

### Briefing Claude on the other computer
Claude's memory and chat history stay on the machine where they were created.
On the other computer, Claude only knows what's in the repo. To bridge that gap:

1. **Before leaving**, ask Claude: *"Summarise where we are: current phase,
   what's done, what's next, open decisions."* Paste the answer into
   `docs/HANDOFF.md` (status, open tasks, decisions, notes), then commit and push.
2. **On arrival**, paste:

```text
Continuing work from my other computer.
1. Read CLAUDE.md, docs/HANDOFF.md, docs/AUDIT_2026-12.md and docs/SPEC.md.
2. Run `git status`, `git log --oneline -10` and `git branch -a`, and tell me
   which branch we're on and what was last completed.
3. Run `.venv\Scripts\python -m pytest` and report the result.
4. Do NOT redo completed work, do NOT add packages beyond those in
   pyproject.toml without asking, and do NOT commit or push without my approval.
Then propose the next small step and wait for my OK.
```

---

## Cheat sheet

| Moment | Commands |
|---|---|
| Leaving | `git status` → `pytest` → `git add …` → `git commit` → `git push` → `git status` |
| Arriving | `git status` → `git fetch` → `git switch <branch>` → `git pull` → `pytest` |
| Mid-feature stop | WIP commit + push (never a stash) |
| New feature | `git switch main` → `git pull` → `git switch -c feat/…` |
