# Releasing ChatboxRAG (for the maintainer)

Written for someone who has never published a Python package. You run every step yourself.
Nothing here needs a secret to be written into the repository. **Never paste a token into a
file in this repository, into a commit, into an issue or into a chat.**

## 0. Two rules to understand first

1. **A version can never be uploaded twice.** PyPI and TestPyPI both refuse a file whose
   version already exists, even if you deleted it. A mistake means a new version number. So the
   trial run on TestPyPI uses `0.1.0rc1` (release candidate 1), and the real release uses `0.1.0`.
   If the trial finds a problem, fix it and try `0.1.0rc2`.
2. **The version number lives in one place:** `__version__` in `src/chatboxrag/__init__.py`.
   `pyproject.toml` reads it from there. Nothing else needs editing for the number.

## 1. One-time setup

### Accounts

1. Create an account on https://test.pypi.org/account/register/ (TestPyPI, a practice copy).
2. Create an account on https://pypi.org/account/register/ (the real one). The two accounts are
   separate, with separate tokens. Turn on two-factor authentication on both (they require it).

### API tokens

A token is a long password that can only upload packages.

1. TestPyPI: Account settings, "API tokens", "Add API token". The name is up to you (for example
   `chatboxrag-test`). Scope: "Entire account" (a project-only scope is possible only after the
   project exists). Copy the token (it starts with `pypi-`). It is shown **once**.
2. PyPI: the same on https://pypi.org/manage/account/token/.
3. Store each token somewhere private, for example your password manager.
4. After the first successful upload of the project to PyPI, create a new token scoped to the
   project `chatboxrag` only, and delete the "Entire account" token.

### Tools

In the project folder:

```bash
source .venv/bin/activate
pip install --prefer-binary -e ".[dev]"     # includes build and twine
```

### How twine finds the token

Use environment variables, set only in the terminal window you use for the upload. Type the
token at the prompt so it does not stay in your shell history:

```bash
read -s TWINE_PASSWORD        # paste the token, press Enter (nothing is shown)
export TWINE_PASSWORD
export TWINE_USERNAME=__token__
```

Close the terminal window afterwards. (Alternative: a file `~/.pypirc` in your home folder with
`chmod 600`, never inside the repository.)

## 2. Before every release

```bash
git status                       # clean, on main, up to date with origin/main
pytest
ruff check . && ruff format --check .
mypy src
```

Check that CI on GitHub is green for all Python versions (3.11, 3.12 and 3.13). Add the
`Programming Language :: Python :: 3.12` classifier to `pyproject.toml` once the 3.12 job has
passed, if it is not there yet.

## 3. Trial run on TestPyPI (version 0.1.0rc1)

1. Edit **one line** in `src/chatboxrag/__init__.py`:

   ```python
   __version__ = "0.1.0rc1"
   ```

2. Build and check:

   ```bash
   rm -rf dist build
   python -m build
   twine check dist/*
   ls dist                       # chatboxrag-0.1.0rc1.tar.gz and chatboxrag-0.1.0rc1-py3-none-any.whl
   ```

3. Upload (with the token variables from step 1 set to your **TestPyPI** token):

   ```bash
   twine upload --repository-url https://test.pypi.org/legacy/ dist/*
   ```

4. Look at https://test.pypi.org/project/chatboxrag/ . The README should display correctly.
5. Install it in a brand-new environment. The dependencies are on the real PyPI, not TestPyPI, so
   add it as the extra index:

   ```bash
   python -m venv /tmp/trial && source /tmp/trial/bin/activate
   pip install --prefer-binary --pre \
     --index-url https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple/ \
     chatboxrag==0.1.0rc1
   python -c "import chatboxrag; print(chatboxrag.__version__)"
   deactivate
   ```

   (Someone could upload a package with the name of one of the dependencies to TestPyPI. Use the
   trial environment only for this check and delete it afterwards.)
6. If something is wrong, fix it, set `0.1.0rc2`, and repeat from step 2.

## 4. The real release (version 0.1.0)

1. Edit the same line back:

   ```python
   __version__ = "0.1.0"
   ```

2. In `CHANGELOG.md`, change `## [0.1.0] - unreleased` to the real date, for example
   `## [0.1.0] - 2026-12-20`.
3. Commit these two changes on `main` and push (`git commit`, `git push`; you do this yourself).
4. Build, check, upload with your **PyPI** token in the variables:

   ```bash
   rm -rf dist build
   python -m build
   twine check dist/*
   ls dist                       # must say 0.1.0, not rc1
   twine upload dist/*
   ```

5. Check https://pypi.org/project/chatboxrag/ and try it in a new environment:

   ```bash
   python -m venv /tmp/final && source /tmp/final/bin/activate
   pip install --prefer-binary chatboxrag
   python -c "import chatboxrag; print(chatboxrag.__version__)"
   ```

6. Tag the release and push the tag:

   ```bash
   git tag -a v0.1.0 -m "ChatboxRAG 0.1.0"
   git push origin v0.1.0
   ```

   On GitHub, "Releases", "Draft a new release", choose `v0.1.0`, paste the 0.1.0 section of the
   changelog.

## 5. A fix release (for example 0.1.1)

1. Fix the problem, with a test. Run the checks from section 2.
2. Set `__version__ = "0.1.1"` in `src/chatboxrag/__init__.py`.
3. Add a `## [0.1.1] - date` section at the top of `CHANGELOG.md` (what was fixed).
4. Commit and push. Then build, check, upload, tag `v0.1.1` as in section 4.
   For a risky change, try `0.1.1rc1` on TestPyPI first.

A broken release cannot be replaced. On PyPI you can "yank" it (the project's "Manage" page) so
that `pip install` skips it, and you publish the next version.

## 6. If something goes wrong

- `403 Forbidden` or "Invalid or non-existent authentication": the wrong token, or a TestPyPI
  token used on PyPI (or the other way round). Check `TWINE_USERNAME=__token__`.
- "File already exists": the version was uploaded before. Raise the version number.
- "The name is too similar to an existing project" or "name is already taken": stop and choose
  another name before anything else.
- You pasted a token somewhere it should not be: open the token page, delete the token, create a
  new one.
