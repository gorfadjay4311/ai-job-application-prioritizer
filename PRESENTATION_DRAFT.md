# Presentation draft: AI-Based Job Application Prioritizer

17 slides plus backups, for the B.Tech project defence, Department of Electronics and Communication
Engineering, SVNIT Surat. About 12 to 15 minutes, then questions.

Speakers (swap freely): Samarth slides 1-6, Pradnya 7-12, Princy 13-17 and the backups.

Where the numbers come from: the LaTeX report (chapters 1-6), `README.md`, `docs/eval_protocol.md`,
`jobfeed/skills_meta.py` and the old outline in `svnit-job-prioritizer-report/presentation/deck_outline.md`.
Anything we could not source is marked `[CITE OR CUT]`. Anything still being measured is a `{{PLACEHOLDER}}`.
Anything only the team can fill in is marked `[Team: ...]`.

## Deck style (applies to every slide)

- Off-white background, near-black text, grey for secondary text. One accent colour only (we suggest a
  burnt orange, around #C2410C). Tier colours are shades of that one accent: Tier 1 solid, Tier 2 a 40% tint,
  Tier 3 plain grey.
- Headlines left-aligned, sentence case, never centred. Two type sizes per slide at most, with a big gap
  between them. Numbers in a monospace face.
- Charts look hand-drawn (rough.js or Excalidraw style: slightly wobbly strokes, flat fills), but every bar
  is drawn to its real value and the y-axis starts at zero.
- Screenshots are plain captures of our own app. No device mockups, no drop shadows.
- No icons, no card grids, no gradients, no stock photos of robots or brains.

---

## Slide 1: AI-Based Job Application Prioritizer: an open, explainable pipeline

- B.Tech final-year project, Dept. of Electronics and Communication Engineering, SVNIT Surat, 2026-27
- Samarth Kala (U23EC132), Pradnya Pagare (U23EC039), Princy Shekhaliya (U23EC067)
- Guide: PK Shah, Associate Professor

[VISUAL PROMPT] Left-aligned title in a heavy weight, about 54 pt, filling the top-left two thirds and
broken after "Prioritizer". Only the word "explainable" is in the accent colour. Names below in 18 pt
regular with the roll numbers in monospace, the guide on a separate line in grey. SVNIT logo small in the
bottom-left corner. The right third holds a real screenshot of the app's shortlist (top three rows, tier
colours visible), cropped so it runs off the right edge of the slide. The eye goes to the title first, then
slides right and down to the screenshot.

Speaker note: "We built a tool that reads live job postings, ranks them against your resume on your own
laptop, and tells you why each one landed where it did." Then introduce the three of us and our guide.

---

## Slide 2: The 100-500 problem

- One job-board search can return anywhere from 100 to 500 open postings. That range is the problem as we
  saw it in our own searches, not a measured statistic.
- At 4 minutes per posting (our assumption), 100 postings cost 6.7 hours of reading and 500 cost 33.3 hours.
- In an employer survey by Harvard Business School and Accenture, 88% agreed that qualified candidates get
  screened out for not matching the exact criteria in the posting (Fuller et al., 2021). So the reading has
  to be about skills.

[VISUAL PROMPT] Vertical bar chart, hand-drawn style, filling the left 60% of the slide. Five bars:
100, 200, 300, 400 and 500 postings on the x-axis; reading hours on the y-axis at 6.7, 13.3, 20.0, 26.7
and 33.3. Bars in grey, the 500 bar in the accent. A dashed horizontal line at 8 hours labelled "one working
day". Small caption under the chart, bottom-left: "4 min per posting, assumed. Arithmetic, not
measurement." On the right, one number very large, "33 h", with "to read one search" under it in small grey
type. No pie or donut charts.

Speaker note: Say clearly that 4 minutes is our assumption and the chart is arithmetic. If anyone wants to
say "students send 100 to 500 applications", that needs a source first [CITE OR CUT].

---

## Slide 3: Competitive landscape

- The tools a student actually opens all sit on the closed side, and most give no reason for a ranking.
- Jobscan comes closest on explanation: a 0-100 match rate plus missing keywords. But the scoring method
  is unpublished, and after 5 free scans a month it costs US$49.95 a month.
- Ours sits alone in the open, explainable corner. It runs free on the student's laptop and lists matched
  and missing skills for every posting.

[VISUAL PROMPT] A 2x2 matrix drawn by hand. x-axis from "Closed" (left) to "Open" (right), y-axis from
"Black-box" (bottom) to "Explainable" (top). Product names as plain text labels, no logos: LinkedIn, Indeed
and Glassdoor clustered low on the left; Simplify a little above them; Jobscan in the upper-left quadrant,
close to the vertical midline. "Our tool" sits alone in the top-right in the accent colour, with a short
handwritten note next to it: "matched + missing skills, open source". Leave the rest of the top-right
quadrant empty on purpose. That empty space is what the slide is about.

Speaker note: The placements are our reading of each product's public pages, so say "our reading" out loud.
The Jobscan and LinkedIn facts are from report Chapter 2; check Simplify, Indeed and Glassdoor on their live
sites the week before the viva.

---

## Slide 4: What was missing, and what we set out to build

- We found no tool that ranks many live postings for the applicant, explains each rank with skills, runs
  locally, costs nothing and publishes its own evaluation.
- Our goal: rank about 100 live postings against one resume on the student's own laptop, and say why for
  each one.
- Then measure it against a keyword baseline and a pure-embedding baseline, failure cases included.

[VISUAL PROMPT] The research-gap table from report Chapter 2 (person-job fit models, platform
recommenders, Jobscan, LinkedIn Premium, this project) redrawn as a plain five-row table. Column heads:
Serves, Data needed, Explanation, Runs locally, Cost. Other rows in grey; our row in black with the accent
used only on the "Yes" under "Runs locally" and on "Free". Table sits low and left; the headline gets the
top third alone.

Speaker note: Each column of this table is one thing a student cares about. We are the only row that says
yes to all of them, and the rest of the talk is about whether the ranking is actually any good.

---

## Slide 5: The pipeline, from live feed to a 12-job shortlist

- Fetch Arbeitnow and Remotive, clean the HTML, drop duplicates, then filter out Senior, Lead and Principal
  titles.
- TF-IDF recall runs first because it is cheap. Then each surviving posting gets four scores: skill
  overlap, semantic similarity, experience and title.
- Hybrid score, then tier, then at most 2 postings per company. The top 12 are shown.

[VISUAL PROMPT] A left-to-right flow of hand-drawn boxes, each box's height proportional to how many
postings are still in play at that stage, so the boxes shrink as you read. Put real counts in them from one
live run: the app prints "Scanned N raw jobs. After cheap recall: M. Shortlisted: K." Copy those three
numbers. A bracket under the first three boxes reads "once per feed refresh"; a bracket under the rest reads
"once per resume". Only the final "12" box is in the accent.

Speaker note: Walk it left to right in one breath. The point is that the slow model never sees the whole
feed.

---

## Slide 6: Data, labels and how we scored the rankings

- One live snapshot of 100 postings. Five synthetic personas (software, ML, data analyst, frontend,
  embedded) with 1 to 4 years of experience, so no real student's resume is in the study.
- 30 postings judged per persona, 20 picked by our funnel and 10 from outside it: 150 pairs, 74 distinct
  postings. Labels 0-3 came from an LLM (ChatGPT) under our written rubric.
- Metrics: NDCG@10 for ranking quality and Precision@12 (label 2 or 3) for the shortlist. Why 12 and not
  10: [Team: VERIFY your real reason before the viva].

[VISUAL PROMPT] Left column, large type: the rubric as four lines. "3 Strong fit", "2 Good partial fit",
"1 Weak fit", "0 Not relevant". Right two thirds: hand-drawn horizontal stacked bars, one per persona,
showing label counts L0/L1/L2/L3. Software 11/10/8/1, ML 15/9/6/0, Data 12/12/4/2, Frontend 20/8/1/1,
Embedded 16/9/3/2. L0 and L1 in two greys, L2 in the accent tint, L3 in solid accent. Caption: "Only 28 of
150 pairs are relevant."

Speaker note: Say "LLM-assisted labels" before anyone asks. Also mention that 21 of the 74 judged postings
came in with escaped HTML, which is why cleaning is stage two and not an afterthought.

---

## Slide 7: A hand-built list of 100 skills

- 100 canonical skills, 180 aliases, 15 categories. "k8s" becomes Kubernetes, "sklearn" becomes
  scikit-learn.
- 13 short aliases are case-sensitive because they are also English words (Go, C, React, Spark, ML).
  "React to feedback" is not React, and "Grade C" is not C.
- Skill overlap = matched skills / skills the posting names. Same resume and posting, same answer, every
  time.

[VISUAL PROMPT] A real excerpt from one posting in the evaluation pool, set in monospace across the top
half. Skills the frontend persona has are underlined in the accent; skills it lacks are underlined with a
grey dashed line. A small corner label in the accent: "overlap 2/4" (use the real count from the excerpt
you pick). Bottom-left, in a thin code strip, the C++ pattern `(?<![\w+])c\+\+(?![\w+])`. Nothing on the
right half except white space and the headline's tail.

Speaker note: This is the part of the score an examiner can check with their own eyes, and we wanted it
checkable more than clever.

---

## Slide 8: Long postings and the 256-token window

- all-MiniLM-L6-v2 turns text into a 384-number vector, but it reads at most 256 word pieces, and most
  postings run longer.
- Our code cuts each text into 128-word windows that overlap by 64 words, embeds every window and averages
  them into one vector before taking the cosine.
- In ECE terms: overlapping frames of a long signal, and cosine as a normalised correlation, the same
  statistic a matched filter computes.

[VISUAL PROMPT] One long posting drawn as a horizontal strip of grey text lines. Above it, overlapping
brackets mark the 128-word windows, each offset by 64 words, alternating accent and grey so the overlap is
visible. Each bracket drops an arrow to a short bar (its vector). The bars merge into one bar labelled
"mean", which meets the resume's bar at a small "cos" node. Diagram flows top-left to bottom-right.

Speaker note: Take your time here; the ECE examiners will lean in. Before the viva, fix one mismatch: report
Chapter 3 says we take the best chunk (max), but `embed_long_text` in the current code averages the windows.
Either change the report or the code so they agree.

---

## Slide 9: Results on 150 labelled pairs

- Embeddings beat keywords. NDCG@10 went from 0.647 (TF-IDF) to 0.740 (semantic) and 0.743 (fusion);
  P@12 from 0.283 to 0.334 and 0.333.
- Fusion vs semantic is a 0.003 gap. One swap of two neighbouring results in one persona moves the mean by
  that much, so we call it a tie that comes with an explanation.
- Hybrid 3-tier on the same pool: NDCG@10 0.692, P@12 0.333. It ranks worse than fusion and buys
  the explanation: a tier, a reason and a learning plan per job. The best P@12 here is 0.467.

[VISUAL PROMPT] Grouped bar chart, hand-drawn, lower-left two thirds of the slide. Two groups, NDCG@10 and
P@12, four bars each: TF-IDF (grey), Semantic (grey), Fusion (solid accent, the bar the eye should land on),
Hybrid 3-tier (outline only, so it reads as the trade-off bar). Values printed on top of each bar in monospace.
A dashed line across the P@12 group at 0.467 labelled "ceiling on this pool". y-axis 0 to 1. A short margin
note on the right: "+14.8% NDCG@10 over keywords".

Speaker note: These are the published numbers. Flag it honestly: re-running the current code gives fusion
0.746 NDCG@10 and 0.317 P@12, because we changed the fusion rule after the report numbers went out and fixed
the skill extractor since. The hybrid comes in at 0.692, below fusion. Most of the drop is the frontend
persona (0.438), where one German posting lands in Tier 1 on this unfiltered pool and the one relevant React
posting lists 24 skills. Full write-up in results/ranking_validation.md.

---

## Slide 10: Where keywords won: the frontend persona

- Frontend persona, NDCG@10: TF-IDF 0.811, semantic 0.712. Plain keyword matching won.
- Frontend postings are mostly framework names (React, TypeScript, Next.js). IDF rewards rare exact names,
  and an averaged embedding blurs them into general words like "build" and "team".
- Only 2 frontend postings were relevant. Moving the one label-3 posting from first to third costs about
  0.088, nearly the whole gap.

[VISUAL PROMPT] Left 40%: two tall hand-drawn bars, 0.811 in the accent and 0.712 in grey, values on top.
Right 60%: a plain crop of the Fluence full-stack posting's text from the snapshot, mostly greyed out,
with "React" and "Next.js" circled by hand in the accent. The bars sit slightly higher than the text crop so
the eye reads bars first, then text.

Speaker note: Say this one with confidence; it is a result we found, and it is the reason skill overlap gets the biggest
weight in the hybrid score on the next slide.

---

## Slide 11: The hybrid score

- Score = 0.40 x skill overlap + 0.30 x semantic similarity + 0.20 x experience alignment + 0.10 x title
  match.
- Experience alignment is 1.0 when the resume meets the posting's years, 0.5 when it is within a year,
  and 0 otherwise. Years are read from phrases like "3+ years".
- We set the weights by hand. With no application outcomes to learn from, there is nothing to train on yet.

[VISUAL PROMPT] The formula written large down the left side, one term per line. Beside each term, a
horizontal bar whose length is its weight (40, 30, 20, 10), only the 0.40 bar in the accent. On the right,
one worked example from a real run: the frontend persona's top posting with its four component values and
the final score. [Team: fill those five numbers from the app's "Why this job?" panel.]

Speaker note: Skill overlap gets the most weight for two reasons we can defend: it is the part a student
can act on, and the frontend case showed exact names matter. Learning the weights is future work.

---

## Slide 12: Three tiers, not one long list

- Tier 1, Top priority: more than 70% of the posting's skills matched and the experience requirement met.
- Tier 2, Good fit, learn a skill: 40-70% matched, or experience within a year of what the posting asks.
- Tier 3, Needs a few skills: under 40% matched. Still shown, so nothing is hidden from the student.

[VISUAL PROMPT] A hand-drawn pyramid pushed to the left half, three horizontal bands of equal height.
Top band solid accent "Tier 1", middle band 40% accent tint "Tier 2", bottom band grey "Tier 3". To the right
of each band, in a column, the rule in one short line and the count of postings that landed there in a real
frontend-persona run: Tier 1: 1, Tier 2: 2, Tier 3: 27 (its 30 pooled postings) (read `stats["tier_counts"]`). Keep band heights equal even if
the counts are not pyramid-shaped; let the numbers tell the truth.

Speaker note: The tiers answer the question a student actually has, "should I apply today, apply after a
week of work, or leave it?" The 70% and 40% cut-offs are ours, set by hand.

---

## Slide 13: Effort vs chance for every missing skill

- For each missing skill the app shows rough weeks to learn it and how often postings ask for it, then a
  verdict: Quick win, Worth it or Skip for now. Two in-between labels cover the edge cells.
- From our table: React, 2 weeks, high demand: Quick win. Kubernetes, 12 weeks, high: Worth it. Android,
  10 weeks, medium: Skip for now.
- Both numbers are our team's estimates. They are not survey data and not measured demand, and the app
  marks any skill outside the table as estimated.

[VISUAL PROMPT] A 3x3 grid drawn by hand: rows are demand (High, Medium, Low), columns are effort
(under 4 weeks, 4-8, over 8). Each cell holds its verdict word in small type; the Quick win cells are shaded
with the accent tint, Skip for now cells left white. Plot React, Kubernetes and Android as small dots with
labels in their cells. Grid sits right of centre; the headline and a one-line caption "estimates, not
data" sit top-left.

Speaker note: Say the word "estimates" twice. The values come from `jobfeed/skills_meta.py`; re-check the
three examples there the day before, because the table may still change.

---

## Slide 14: Live jobs on every load, with an honest fallback

- When the app opens it calls Arbeitnow and Remotive in parallel, with a 5-second timeout, and caches the
  result for 15 minutes.
- If the fetch fails, it falls back to the stored snapshot and shows a warning on screen. Old jobs are never
  shown as live.
- Cold-load time on our laptop: [CITE OR CUT] (read `elapsed_s` from a real cold start and quote the
  machine).

[VISUAL PROMPT] Two real screenshots of the same page, different sizes. The larger one on the left is a
normal load showing the live-feed line (source, job count per source, fetch time). The smaller one sits on
the right, lower down and slightly overlapping, captured with Wi-Fi switched off so the snapshot warning
banner is visible. One hand-drawn accent arrow from the banner to a margin note: "the user always knows
which data they are looking at".

Speaker note: If the viva room has no internet, this slide becomes the demo. Show the warning, then show
that the ranking still works on the snapshot.

---

## Slide 15: What the student sees

- One resume box at the top: upload a PDF or DOCX, or paste the text.
- A shortlist of up to 12, colour-coded by tier, with matched skills and missing skills on every row.
- "Why this job?" opens the four score parts and the effort-vs-chance list for that posting.

[VISUAL PROMPT] Real screenshot, frontend persona, cropped to the resume hero and the first four shortlist
rows, filling the left two thirds. A second screenshot of one opened "Why this job?" panel overlaps the
bottom-right corner. Three short hand-drawn accent arrows with labels: "tier colour", "missing skills",
"why". Use a persona resume, never a real person's.

Speaker note: If a live demo is allowed, switch to the app here and paste the frontend persona. Otherwise
talk over the screenshot and point at the three arrows in order.

---

## Slide 16: What this does not prove yet

- Labels came from one LLM, in one pass, reading 1,000-character previews. No human has checked them yet.
- Same-author circularity: we wrote the personas, the rubric, the skill list and the hybrid weights, then
  measured our own system with them.
- The ontology has 100 skills and is English only (one relevant German posting was missed). One snapshot,
  64 of 74 judged postings from Arbeitnow, a mostly European feed.

[VISUAL PROMPT] Text only, on purpose. Three left-aligned blocks in large type with generous space between
them. Next to each block, in small grey monospace, the fix it maps to on slide 17 (for example "human labels
+ kappa"). No chart, no decoration.

Speaker note: We would rather list these ourselves than have them found. Each one has a concrete fix on the
next slide.

---

## Slide 17: What comes next, and the one thing to remember

- Next: two human labellers on the same 150 pairs with Cohen's kappa; clean HTML and detect language before
  recall; more personas and a resume-level bootstrap with 5,000 resamples, as our protocol says.
- Later: replace the guessed demand numbers with skill counts from the live feed itself, and learn the
  weights once real application outcomes exist.
- The one thing: on our pool, embeddings beat keywords by about 0.1 NDCG@10, and the skill explanation
  cost nothing in accuracy.

[VISUAL PROMPT] Left two thirds: two short columns headed "Next" and "Later" in grey small caps, items in
regular weight. Right third, bottom-aligned: a large "Questions?" in black, with the repository link or QR
code below it in small type. The takeaway line sits above the columns in the accent colour, one line, no box.

Speaker note: Read the takeaway line slowly. Then stop and wait for the first question.

---

## Backup slides (show only if asked)

**Q1. Fusion beats semantic by 0.003. Is that significant?**
No, and we don't claim it is. For the software persona, swapping a label-2 result at rank 3 with a label-0
result at rank 4 moves its NDCG@10 by 0.014 and the five-persona mean by about 0.003. That is the whole gap.
Our claim is that fusion matches semantic accuracy and adds an explanation. A significance test needs more
personas.

**Q2. Why should we trust labels from ChatGPT?**
For a first evaluation, recent work (Thomas et al., SIGIR 2024) found carefully prompted LLM labels close to
human labellers. Ours were single-pass and read 1,000-character previews, so we call them LLM-assisted and
the next step is two human labellers on the same 150 pairs, with Cohen's kappa.

**Q3. Where do 0.40 / 0.30 / 0.20 / 0.10 come from?**
We chose them. There is no outcome data to learn weights from, so we put the most weight on the signal a
student can check and act on (skill overlap), and the frontend case backed that choice. Once applications
and replies are tracked, the weights can be learned instead.

**Q4. The report says fusion NDCG@10 is 0.743, but your code gives 0.746. Which is right?**
Both, for different code. 0.743 and 0.333 are what we published. After that we changed the fusion rule
(0.749 on re-run), then fixed a skill-extractor bug that read the French "C'est" as the C language, which
gives 0.746 and 0.317 today. NDCG went up a little and P@12 went down, so we did not swap the new numbers in
quietly.

**Q4b. Your new hybrid ranks worse than fusion. Why ship it?**
Because a ranking you cannot act on is only half the job. The hybrid scores 0.692 against fusion's 0.746,
and we report that. In return every job gets a tier, the skills behind it and the cost of closing the gap.
The validation also shows no label-3 posting fell into Tier 3. Learning the weights from real application
outcomes is the next step, not hand-tuning them on these 150 labels.

**Q5. Why Precision@12 and not @10?**
[Team: VERIFY and write your real reason here. If there is none, say plainly that 12 is about the number of
postings one person can read carefully in one sitting, and that the choice was made before looking at
results.]
