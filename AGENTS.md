<!-- BEGIN KF AGENT POLICY: source=https://github.com/kfuku52/kf-agent-policy; version=15; sha256=5b1ab97e403fd5da6de89933816e78c124a0d6d6cfc52d395f8639cf4d33824d -->
# Common agent policy

Repository-specific instructions refine or override these defaults.

## Goal and deliverables

Identify the requested outcome, deliverables and observable acceptance criteria.
Use relevant examples and contracts to choose a check that could fail. For a review,
investigation or plan, deliver that analysis. For implementation, keep working
through verification within the authorized scope. Resolve routine choices
without asking for approval of intermediate steps.

## Execution and verification

- Choose the simplest approach that meets the criteria. For long work, check
  progress against them and resume unfinished items after interruptions.
- Exercise affected behavior in the actual target. Use the repository's checks
  for the change and phase. On failure, diagnose the cause, correct it within
  scope and rerun affected checks. Change approach if progress stalls. Never
  weaken checks or hide errors to get a pass.
- If a decision, permission or dependency blocks one part, finish independent
  work. Verify the outcome of an uncertain external write before retrying.
  Stop at verified completion, an explicit limit or a concrete blocker
  with no authorized way forward.
- Finish by checking each deliverable and reviewing the diff. Report results,
  evidence and any unmet criteria, including skipped checks and blockers.

## Document editing

In Word and similar editors, use the application's default user name for new
tracked changes and comments, with configured initials as-is where supported,
unless explicitly directed otherwise. Never guess missing values or use the
assistant's name as a fallback. Preserve attribution for the original creator
and existing reviewers. Verify attribution in the saved document.

## Repository constraints

- Inspect the worktree and preserve unrelated edits. Keep the task branch or
  use the default branch for new work unless directed otherwise.
- Preserve public APIs, formats and saved data unless a breaking change is
  authorized. Update affected consumers, tests and docs together.
- Validate at trust boundaries and after relevant mutation. Reuse internal
  guarantees. Add runtime checks for concrete failure modes or requirements.
  Keep one-off audits out of normal runs.
- Require demonstrated incompatibility for library pins or upper bounds.
  Keep reproducibility locks separate.

Use the matching skill in `.agents/skills/` for the work in scope.

| Work | Skill | Acceptance |
| --- | --- | --- |
| GitHub push or release | `prepare-github-push` | Version bumped for push, protections and scope preserved |
| Software performance | `benchmark-performance` | Comparable measurements and equivalent results |
| GitHub Actions | `optimize-github-actions` | Required coverage retained, no untrusted PR code on self-hosted runners |
<!-- END KF AGENT POLICY -->

# Working in kftools

- Use [README.md](README.md) for the public module map and
  [docs/development.md](docs/development.md) for setup and check selection.
  This is a Python library with no installed CLI. Public entry points are
  `kftools/kf*.py`; shared tree, table, and regression helpers are private
  modules used by those APIs. Follow their callers when choosing tests.
- From the repository root, create a Python 3.14 venv with
  `python3.14 -m venv .venv`, then `make install PYTHON=.venv/bin/python`.
  Use this interpreter explicitly; a system Python may lack the dev tools.
  Do not regenerate dependency snapshots as part of routine setup.
- Use `make test PYTHON=.venv/bin/python` for local runtime feedback,
  `make lint PYTHON=.venv/bin/python` and
  `make typecheck PYTHON=.venv/bin/python` for quality checks, and
  `make check PYTHON=.venv/bin/python` before delivery. The development guide's
  [change-to-check table](docs/development.md#choose-checks-for-a-change) gives
  focused test selections and separates local checks from network/install work.
  Use [verify-kftools-change](.agents/skills/verify-kftools-change/SKILL.md) when
  deciding and executing affected verification; do not substitute a focused
  subset for the delivery check.
- Before changing numerical behavior, defaults, mutations, labels, or output
  columns, read the relevant [data semantics](docs/data-semantics.md); for
  parsers, also read [file formats](docs/file-formats.md). Preserve expression
  scales, model support, branch IDs/missing-value conventions, tree-copy
  behavior, and regression defaults unless a behavior change is requested.
  Public annotations and `py.typed` are part of the supported API. Keep runtime
  compatibility with Python 3.10 even though type checks run on 3.14.
- Do not hand-edit generated `build/`, `dist/`, `kftools.egg-info/`, caches, or
  `.venv/`. Preserve pre-existing artifacts and unrelated files; `make clean`
  removes build artifacts and coverage. Keep example outputs in a temporary
  directory. Do not initialize/update the user's NCBI database for routine
  verification; taxonomy tests use fakes and real annotation may download data.
- Check public behavior through the affected callers. The push version source
  is `kftools/__init__.py`.
