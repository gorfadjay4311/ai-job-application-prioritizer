# Deployment Checklist

- **Date:** 2026-12-08
- **Commit tested:** `e9ecef2` (e9ecef24ffc3547bf39b9ccc2bb70a9912f07c3a), plus uncommitted work in the tree: Agent 4's edits to `experiments/pooled_eval.py`, `results/*`, `PRESENTATION_DRAFT.md` and the new `tests/test_pooled_eval.py` (since committed as `b5fec08`), and the fixes listed below (not committed).
- **Machine:** macOS (Apple Silicon), `.venv` Python 3.11, Streamlit 1.68.0, Chromium driven by Playwright.
- **Who ran it:** Agent 5 (deployment and pipeline testing).

Each result below was observed, not assumed. NOT RUN means the check could not be completed here, and the reason is given.

## 1. Results

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Full test suite | PASS | `.venv/bin/python -m pytest tests/ -v -p no:cacheprovider` gave `385 passed, 16 warnings in 18.10s` (0 failed, 0 skipped, 0 xfail). First run, before Agent 4 added `tests/test_pooled_eval.py`, gave `380 passed in 15.85s`. Target was 205+. |
| 1b | Tests with the network blocked | PASS | Same suite with `HTTPS_PROXY=http://127.0.0.1:9` and `HF_HUB_OFFLINE=1`: `385 passed in 13.19s`. No test needs the internet once the model is cached. |
| 2a | New UI loads | PASS | Headline "Which jobs should you apply to first?", one button "Analyze My Fit", 0 radio buttons. Status line: "181 live jobs from Arbeitnow + Remotive, fetched 02:00". Cold load to first render, live fetch included: **3.7 s**. |
| 2b | Five sample personas give a tiered shortlist | PASS | All five rendered 12 rows with tier badges and no exception. Counts in section 2. |
| 2c | "Why this job?" panel | PASS | Clicking a row opens matched skills, missing skills, the Effort vs. Chance table (Skill, Effort in weeks, Demand, Verdict) and the score breakdown. Example, ML engineer, row 4 "Senior Data Engineer": CI/CD 2 wk High Quick win; AWS 8 wk High Worth it; Azure 8 wk Medium Worth it if relevant. A row with no missing skills shows "Nothing missing for this one." instead of a table. |
| 2d | Empty input | PASS (after fix 1) | Cleared box, clicked Analyze: warning "Add your resume first. Upload a PDF or DOCX, or paste the text." No traceback. Before fix 1, the previous persona's shortlist stayed on screen under the warning. |
| 2e | Whitespace-only input | PASS | Spaces, tabs and newlines: same friendly warning, no shortlist, no exception. Also tried "python sql": "That is too short to rank against..." |
| 2f | Offline fallback | PASS | (i) `PRIORITIZER_FEED=snapshot`: warning "Showing cached snapshot from 7 Dec 2026, 04:00." and status "100 saved jobs ... fetched 7 Dec, 04:00", load 0.35 s. (ii) Real network loss, simulated with a dead proxy and no env flag: live fetch failed and the app fell back on its own in 1.9 s with "Showing cached snapshot from 6 Dec 2026, 22:30 UTC. Arbeitnow and Remotive returned no jobs or did not respond in time." |
| 2g | Narrow viewport, 390 px | PASS | `documentElement.scrollWidth` = 390 on the hero and on the open shortlist, 0 elements past the right edge. Company, Skill match and Missing columns are hidden on purpose at this width; title, tier and the Why panel still work. |
| 2h | Browser console | PASS | 0 errors and 0 warnings during normal use. The only console errors in the session log are `ERR_CONNECTION_REFUSED` and WebSocket close 1012, logged at the moments the server was deliberately restarted for check 2f. |
| 3a | `requirements.txt` covers the imports | PASS | Fresh `uv venv --python 3.11` plus `uv pip install -r requirements.txt` (2.3 s, wheels were cached). `import frontend.app, jobfeed.live_fetcher, jobfeed.funnel, jobfeed.skills_meta, backend.matching.pipeline` printed `IMPORT OK 3.11.14`, and the suite passed there too: `385 passed in 15.32s`. App code imports neither pandas nor requests (HTTP uses `urllib`); both arrive anyway through streamlit and transformers. |
| 3b | Dockerfile contents | FAIL, fixed (fix 2) | It did not `COPY jobfeed/`, so the container would have crashed on `from jobfeed.schema import JobPosting`. `frontend/` (style.css, samples.py) and `data/` (skill_ontology.json, live/snapshot_latest.json) were already copied. Port 8501 and the `streamlit run frontend/app.py` entrypoint are right. |
| 3c | `docker build` | NOT RUN (build did not finish) | Docker 28.3.2 daemon was up. The build got through the CPU torch layer, then failed at `pip install -r requirements.txt` with `OSError: [Errno 5] Input/output error`. `docker system df` itself failed with a containerd blob I/O error, and the host disk had **461 MiB free (97% used)**. This is the machine, not the Dockerfile. I stopped the build so it would not fill the disk. Re-run on a machine with ~6 GB free. |
| 3d | CI workflow | PASS with one fix (fix 3) | Installs CPU torch, then `requirements.txt`, caches `~/.cache/huggingface`, runs pytest, then builds the image. `test_live_fetcher.py` patches both adapters, so no network. `test_app_ui.py` forces snapshot mode and sets `HF_HUB_OFFLINE=1`; it runs first alphabetically, so on a cold model cache its full-ranking test would skip, not fail. Fix 3 warms the model before pytest. |
| 3e | Streamlit Community Cloud | NOT RUN (no deploy done) | Read-only review, see section 5. Entrypoint `frontend/app.py` works from the repo root. The usage-stats setting was not in any tracked file (fix 4). |
| 4 | This checklist | Done | |
| 5 | Servers stopped | PASS | `lsof -i :8601` returns nothing; no `streamlit run` processes left. |

## 2. Tier counts and timings per persona

Shortlist size is 12 for every persona. "Time to results" is click to rendered shortlist.

**Live feed (181 jobs after dedupe, fetched 02:00 on 8 Dec):**

| Persona | Tier 1 | Tier 2 | Tier 3 | Time to results | Top row |
|---|---|---|---|---|---|
| Software developer | 1 | 4 | 7 | 12.0 s (first run, model load) | Founding Engineer, True Talent Solutions Partners, 80% |
| ML engineer | 2 | 5 | 5 | 5.4 s | ML Research Engineer (Audio), ai-coustics, 100% |
| Data analyst | 0 | 3 | 9 | 4.9 s | Remote Office Assistant, Coalition Technologies, 100% |
| Frontend developer | 1 | 5 | 6 | 4.9 s | Produktspezialist:in (German-speaking), Creative Force, 100% |
| Embedded systems | 1 | 3 | 8 | 5.4 s | Senior System Integration Engineer (m/f/d), Quantum-Systems GmbH, 100% |

Running the same persona again returns from cache in 0.24 s.

**Snapshot feed (100 jobs, fetched 6 Dec 22:30 UTC):**

| Persona | Tier 1 | Tier 2 | Tier 3 | Time to results | Top row |
|---|---|---|---|---|---|
| Software developer | 0 | 2 | 10 | 12.9 s (first run, model load) | |
| ML engineer | 1 | 4 | 7 | 4.4 s | Account Solutions Architect - Greenfield - France |
| Data analyst | 0 | 3 | 9 | 4.4 s | Remote Office Assistant |
| Frontend developer | 1 | 1 | 10 | 4.4 s | Produktspezialist:in (German-speaking) |
| Embedded systems | 1 | 2 | 9 | 4.4 s | HIL Engineer, Huracan Rocket Engine |

**Other timings:** cold page load with live fetch 3.7 s; snapshot-mode page load 0.35 s; fallback after network loss 1.9 s; server memory after the model is loaded 628 MB RSS.

## 3. Fixes made

| # | File | Change |
|---|---|---|
| 1 | `frontend/app.py` (`run_analysis`) | Clears the old shortlist at the start of every Analyze click, so an empty or too-short input no longer shows a warning above the previous resume's results. |
| 2 | `frontend/app.py` (`_human_date`) | The snapshot warning now shows local date and time, like the status line beside it. Before, the same screen said "6 Dec 2026" in the warning and "7 Dec, 04:00" in the status line. |
| 3 | `Dockerfile` | Added `COPY jobfeed ./jobfeed` (the image could not start without it), `COPY .streamlit/config.toml`, and a `HEALTHCHECK` on `/_stcore/health`. |
| 4 | `.dockerignore` | Added `.venv` and `.pytest_cache` so the build context does not ship the local virtualenv to the daemon. |
| 5 | `.github/workflows/ci.yml` | New "Warm the embedding model" step before pytest, and `-rs` so any skip is printed with its reason. |
| 6 | `.streamlit/config.toml` (new, tracked) | `[browser] gatherUsageStats = false`, `[server] headless = true`, and a light theme matching `frontend/style.css` (primary `#1F1F1D`, background `#FBFAF7`, secondary `#F3F1EC`, `font = "sans-serif"`). Validated with `streamlit config show`. |
| 7 | `.gitignore` | `.streamlit/` became `.streamlit/*` plus `!.streamlit/config.toml`. `git check-ignore` confirms `config.toml` is now tracked and `.streamlit/secrets.toml` is still ignored. |
| 8 | `.devcontainer/devcontainer.json` | The open-file and `streamlit run` paths pointed at `ai-job-prioritizer/frontend/app.py`, a folder that does not exist. Now `frontend/app.py`. |

All 385 tests pass after these changes. I did not change `requirements.txt` (see risk 2).

About the `gatherUsageStats` claim: at this commit the README does not mention it, and `grep -rn gatherUsageStats` found nothing in the repo before fix 6. Either way the old `.gitignore` would have kept any such file out of a deployed copy. Fix 6 and 7 make the setting real and tracked.

## 4. Open risks

1. **Ranking quality the panel may notice.** None of these crash anything, but they are visible:
   - Non-technical roles reach the shortlist with a 100% skill match because the listing names only one or two skills: "Sales Development Representative - German speaking" (Redis) for the Software developer, "Remote Office Assistant" for the Data analyst, "Account Solutions Architect" as the snapshot ML Tier 1.
   - The hero says "Keeps entry-level and junior roles", but `jobfeed/filters.py` deliberately keeps "Senior" and "Lead" titles. The ML shortlist shows "Senior Data Engineer" and "Senior Platform Engineer". Either change the sentence or be ready to explain it.
   - Arbeitnow lists one employer under the company name "Signal Processing Engineer (RF Processing & Analytics)". That is the source's own data (it is in their URL slug), not our parser, but it reads like a bug in the Company column.
   - The Frontend persona's Tier 1 needs native German. Do not lead with it.
2. **Streamlit Cloud will install CUDA torch.** `torch>=2.4.0` from PyPI on Linux resolves to the CUDA build plus the `nvidia-*` wheels (checked with `uv pip compile --python-platform x86_64-manylinux_2_28`), which is several GB. Adding `--extra-index-url https://download.pytorch.org/whl/cpu` at the top of `requirements.txt` resolves `torch==2.15.0+cpu` with no nvidia wheels, but under uv's default index strategy it also pins old `certifi 2022.12.7`, `requests 2.28.1` and `urllib3 1.26.13` from that index. I left it alone because I could not test a real Cloud deploy. Try the extra index on a throwaway Cloud app first.
3. **Cold start on Cloud.** The first ranking downloads all-MiniLM-L6-v2 (about 90 MB) and loads it: 12-13 s locally with a warm disk cache, longer on a cold Cloud container. Memory after load was 628 MB RSS locally; compare that with the current Community Cloud limit before relying on it.
4. **Python version on Cloud** is picked in the deploy dialog (Advanced settings), not from a file. Pick 3.11 to match CI and the Dockerfile.
5. **Docker image unverified.** The fixed Dockerfile has not been built end to end (check 3c). Run `docker build -t job-prioritizer .` and `docker run -p 8501:8501 job-prioritizer` on a machine with free disk before claiming the README's Docker line works.
6. **This laptop is almost out of disk** (461 to 592 MiB free during the run). Docker already hit I/O errors. Free space before the demo; a full disk can also break the model cache or Streamlit itself.
7. **The live feed changes every day.** Counts in section 2 are from 02:00 on 8 Dec. Rehearse the morning of the panel, and keep `PRIORITIZER_FEED=snapshot` ready as the backup.
8. **Fonts load from Google Fonts.** Offline, the page falls back to Georgia and system-ui. Layout holds, it just looks plainer.
9. **Stale README text.** It still says Phase 1 modules are "not yet wired into the Streamlit UI" and lists wiring them in as future work. The current UI does use them.
10. **Warnings in the test run (16).** SWIG `DeprecationWarning`s from PyMuPDF, the `fitz` FutureWarning, and the `get_sentence_embedding_dimension` rename in sentence-transformers. Harmless today; the last one will break on a future sentence-transformers major version.

## 5. Streamlit Community Cloud notes

- Main file path: `frontend/app.py`. The app puts the repo root and `frontend/` on `sys.path` itself, so no packaging is needed.
- Python: choose 3.11 in Advanced settings.
- Needs outbound HTTPS to Arbeitnow, Remotive and huggingface.co. If the job boards are unreachable, the snapshot fallback works (check 2f).
- Usage stats are now off through the tracked `.streamlit/config.toml`.
- No secrets are needed. `secrets.toml` stays gitignored.

## 6. Demo script for the panel

1. Before the panel: run `streamlit run frontend/app.py` and check the status line reads "N live jobs". If it shows the cached-snapshot warning, say so up front; the fallback is a feature.
2. Pick **ML engineer** from "Try a sample resume" and click **Analyze My Fit**. Say: "It ranks today's live listings for this resume and sorts them into three tiers." (Live on 8 Dec: 2 Tier 1, top pick ML Research Engineer at 100% skill match.)
3. Open a Tier 2 row with missing skills, for example "Senior Data Engineer". Say: "This shows which skills match, which are missing, and whether each missing skill is a quick win or worth skipping."
4. Point at the score breakdown and say: "The score is 0.40 skill overlap, 0.30 semantic similarity, 0.20 experience, 0.10 title. It ranks jobs for one resume; it is not a hiring probability."
5. If the network drops, or you are on snapshot mode, use **Embedded systems** instead (snapshot Tier 1: HIL Engineer, Huracan Rocket Engine). Avoid Frontend developer as the lead, because its Tier 1 needs native German.

## 7. Screenshots

In `docs/screenshots/` (copies in the session scratchpad as `deploy_*.png`):

- `ui_hero.png`: landing page, 1440 px.
- `ui_shortlist.png`: ML engineer shortlist, live feed. Suggested Fig 4.1.
- `ui_why_panel.png`: Why panel with the Effort vs. Chance table.
- `ui_empty_input.png`: the too-short-input warning.
- `ui_offline_snapshot.png`: snapshot-mode warning and status line.
- `ui_mobile_hero.png`, `ui_mobile_shortlist.png`, `ui_mobile_why.png`: 390 px wide.
