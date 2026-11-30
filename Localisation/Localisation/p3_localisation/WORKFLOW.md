# How this folder works

| Folder | What it's for |
|---|---|
| `testing/` | Try changes, run tests, experiment. Breaking things here is fine. |
| `final/` | Only code that passed every test. This is what goes to Google Drive (`capstone_p3`) and GitHub. |

## Making a change
1. Edit the code in `testing/`.
2. Run the tests there: `py test_localisation.py`, `py test_bin_assignment.py`, `py test_week4.py`.
3. When you're happy, run `py copy_to_final.py` in `testing/`. It runs all tests again and copies the code to `final/` only if every test passes.
4. Upload the changed files from `final/` to Drive (`capstone_p3`, choose "Replace") and GitHub.

Never edit the code in `final/` directly: change it in `testing/` and copy it over.

`README.md` and `PROGRESS.md` are documents, not code: they live only in `final/` and are edited there directly.
