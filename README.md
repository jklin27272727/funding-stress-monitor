# Funding Stress Monitor
A page that updates every weekday. It shows how hard it is to borrow dollars overnight, tests whether that predicts anything, and shows what rate moves would do to a 10-year Treasury.

- `src/sources.py` downloads and checks data. If a download fails, it keeps the last good copy.
- `src/model.py` has the score, bond math and signal tests.
- `src/update.py` puts the results in `docs/data.json`.
- `docs/index.html` is the page.
- `tests/` checks the math and makes sure the score never uses future data.

Run it: `pip install -r requirements.txt`, `python -m pytest`, `python src/update.py`, then `python -m http.server -d docs`.

Built with AI help. Not investment advice.
