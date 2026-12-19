---
name: fetch_lesson
argument-hint: <youtube-url>
description: Turn a YouTube lesson/lecture/tutorial video into study materials — a structured conspect (lesson notes with table of contents) in Markdown plus the lesson's code as both a Python script (.py) and a runnable Jupyter notebook (.ipynb) that reproduce the lesson's code and examples, saved together in a folder named after the lesson in English, with data files that are used if present and synthesized if not. Use this whenever the user pastes a YouTube URL (youtube.com/watch, youtu.be, shorts) and wants notes, a summary, a conspect/конспект, key points, the lesson content, or code from it — even if they only paste the bare link in a study/course/data-science project, or write in Russian («сделай конспект», «ключевые моменты», «сделай код»).
---

# YouTube lesson → conspect + notebook

Goal: from one YouTube URL, produce a self-contained lesson a student can study from and run. Everything this skill makes goes into a `core/` folder inside the lesson folder; the lesson folder itself is left for the user's own sibling folders (homework, practice, extra notes…):

```
<lesson-slug>/                        # English lesson name, kebab-case, e.g. association-rules
├── core/                             # <core>: everything this skill produces
│   ├── <lesson-slug>.md              # conspect: TOC + lesson content, in English
│   ├── <lesson-slug>.py              # the lesson's code as a plain Python script (percent-format cells)
│   ├── <lesson-slug>.ipynb           # the same code as a notebook, executed and saved with outputs
│   ├── results/
│   │   ├── script_output.txt         # everything the .py printed when run as a plain script
│   │   └── figures/*.png             # every plot the code draws, saved as an image
│   └── data/                         # only if the lesson uses data
│       ├── <real files>              # if they could be obtained
│       └── synthetic_<file>          # written by the notebook when the real file is missing
└── <user's sibling folders>          # not created or touched by this skill
```

`core/` is self-contained: the code runs from `core/`, so `data/` and `results/` live there and all paths in the code and the conspect are relative to `core/`.

Only ever write inside `<lesson-slug>/core/`. Don't create, change or delete anything else in the lesson folder — sibling folders belong to the user. If `core/` already exists (the lesson was fetched before), ask the user before overwriting it; a real data file the user put in `core/data/` must never be deleted.

## 0. The video URL

Arguments passed to the skill: `$ARGUMENTS`

Take the YouTube URL from those arguments or, if they're empty, from the user's message. If there is no YouTube URL in either (e.g. the user just typed `/fetch_lesson`), ask the user for the video URL and wait for it before doing anything else. If several URLs are given, process each video into its own lesson folder.

Create the lesson folder (and its `core/`) in the current working directory unless the user names another place. If the lesson folder already exists with the user's sibling folders in it, just add `core/` next to them. Write everything in English even when the video is in another language (keep a source-language term in parentheses when it helps, e.g. "support (поддержка)") — unless the user asks for another language.

## 1. Get the lesson text

`<skill-dir>` below is this skill's base directory (shown when the skill loads; normally `.claude/skills/fetch_lesson` in the project).

```bash
python3 <skill-dir>/scripts/fetch_lesson.py "<url>" --out <scratchpad>/lesson.txt
```

It writes title, channel, duration, description, links from the description, and the transcript in ~30 s blocks prefixed with `[m:ss]`. Needs `pip install youtube-transcript-api` (install it if missing). Read the whole file — the code part of a lesson is usually at the end and is the most important input for the notebook. An hour-long video is ~70 KB, so read it in parts with the Read tool (offset/limit) rather than one `cat`.

**If it exits with code 2** (transcript unavailable, e.g. blocked), fall back to the built-in browser: open the video URL, click the description's "...more", click "Show transcript", then read the segments with JavaScript (`document.querySelectorAll('transcript-segment-view-model, ytd-transcript-segment-renderer')` → `innerText`). If there is no transcript at all, tell the user and ask them to paste one; don't invent lesson content from the title.

Auto-generated captions are noisy (misheard terms, garbled formulas). Reconstruct the intended meaning from context and the domain — e.g. "Саппорт" is *support*, "fpg/гро" is *FP-Growth*. When a passage is truly unrecoverable, say so in the notes instead of guessing.

## 2. Name the lesson

Translate the video title into a short English lesson name ("Ассоциативные правила" → "Association Rules"); slug = lowercase kebab-case (`association-rules`). If the title is a series label ("Lesson 5"), name it after the actual topic.

## 3. Write the conspect (`<slug>.md`)

The point is that a student can learn the lesson from this file without rewatching. Follow the lesson's own order, and keep every worked example with its actual numbers — the examples are what make the concepts stick, and they are what the notebook will verify.

Structure:

```markdown
# <Lesson Name> — conspect

Source: «<original title>», <channel>, YouTube, <duration> — <url>
Companion code: [<slug>.ipynb](<slug>.ipynb) · [<slug>.py](<slug>.py)

## Contents
1. [<Section>](#anchor)
...

---

## 1. <Section> (m:ss)
<concepts, formulas in code blocks or inline, tables for worked examples, small ASCII diagrams for trees/graphs>

...

## N. Code walkthrough (m:ss)
<what the video's code does step by step: data, libraries, parameters, results it showed>

## Cheat sheet
| Concept | Formula / idea |
```

- Put the start timestamp in each section heading so the user can jump to that part of the video.
- Formulas: write them explicitly (`confidence(X→Y) = supp(X∪Y) / supp(X)`) and say what they mean intuitively.
- Fix obvious mistakes in the video quietly only if trivial; for a real error, keep the video's version and add a short note. Where a walkthrough is garbled in the transcript (not wrong, just unrecoverable), write the standard version of that step and mark it "*(reconstructed — transcript unclear here)*".
- Markdown tables break on a `|` inside a cell, even in inline code: write `P(Y given X)` or `P(Y\|X)` instead of `P(Y|X)`.
- Extras that are useful but not in the video go in a clearly marked "*Not in the video:*" line, so the student knows what was taught.
- Anchors in the TOC must match GitHub-style heading anchors (lowercase, spaces → `-`, punctuation dropped).

## 4. Data files

Look through the transcript and description for data the lesson uses: file names said aloud or shown (`transactions.csv`), links (GitHub, Kaggle, Google Drive, course sites), sklearn/seaborn built-in datasets.

- **Built-in / library datasets** (`load_iris`, `sns.load_dataset`, `fetch_openml`…): just use them in the notebook.
- **A file the user pasted or attached**: copy it into `<core>/data/` under the name the lesson uses.
- **A public download link**: list file name, source, and size if known, and ask the user before downloading into `<core>/data/`. Never download from links you can't verify are the lesson's data.
- **Not obtainable** (most common — course files are often private): the notebook generates it.

In the notebook, every data file goes through the same "real if present, else synthetic" loader, so the user can drop the real file in later and rerun without editing code:

```python
from pathlib import Path
DATA_DIR = Path('data'); DATA_DIR.mkdir(exist_ok=True)

def load_or_generate(name, generate, read=pd.read_csv, write=lambda df, p: df.to_csv(p, index=False)):
    """Use data/<name> if it exists; otherwise build synthetic data, save it as data/synthetic_<name>, and say so."""
    real = DATA_DIR / name
    if real.exists():
        print(f'Using real data: {real}')
        return read(real)
    df = generate()
    write(df, DATA_DIR / f'synthetic_{name}')
    print(f'{real} not found -> generated SYNTHETIC data, saved to data/synthetic_{name}. '
          f'Put the real file at {real} and rerun to use it.')
    return df
```

The synthetic file is saved under a different name so it never masks or overwrites the real one.

Synthetic data should be worth running the lesson on:
- same columns, dtypes, and format as described in the video (column names, ID structure, one row per what);
- plant the patterns/effects the video reports (the rules it found, the correlation it showed, class balance, approximate sizes), so the notebook's results resemble the video's and the methods have something to find;
- fixed random seed, realistic scale (hundreds to tens of thousands of rows — enough for the method, fast to run);
- keep random noise from drowning the planted patterns (e.g. filler items drawn uniformly from the whole catalog dilute a rare item's support) — then check in the notebook that the patterns actually come out;
- convert numpy scalars to plain Python types (`str(x)`, `.tolist()`) — `rng.choice` returns `np.str_`, which breaks some libraries (e.g. mlxtend 0.25 `association_rules`).

Say in a markdown cell above the loader that the file may be synthetic and what was planted, so nobody mistakes synthetic results for real findings.

## 5. Write the code (`<slug>.py` + `<slug>.ipynb`)

Write the code once, as a percent-format Python file saved in `<core>` — it is a deliverable (plain script the user can run, diff, or open in an IDE as cells). Then generate the notebook from it and run both:

```bash
python3 <skill-dir>/scripts/py_to_ipynb.py <core>/<slug>.py <core>/<slug>.ipynb --execute --run-script
```

This builds the notebook, executes it and saves it **with its outputs** (so it reads like a finished report without rerunning), then runs the `.py` as a plain script with a non-interactive matplotlib backend and saves what it printed to `results/script_output.txt`. Both run from `<core>` so `data/` and `results/` paths resolve. (`# %% [markdown]` starts a markdown cell whose lines start with `# `; `# %%` starts a code cell.)

**Figures.** Draw the plots the video showed, and add a few that make the results easy to see (distributions of the data, the model's or algorithm's output, comparisons) — results the student can look at without running anything. Save every figure through one helper defined in the imports cell, so the same PNGs come out of the notebook run and the script run:

```python
import matplotlib.pyplot as plt
FIG_DIR = Path('results/figures'); FIG_DIR.mkdir(parents=True, exist_ok=True)

def save_fig(name):
    """Save the current figure to results/figures/<name>.png and show it (inline in the notebook)."""
    plt.savefig(FIG_DIR / f'{name}.png', dpi=120, bbox_inches='tight')
    plt.show()
```

Give figures descriptive file names (`01_item_frequencies.png`, numbered in notebook order), titles and axis labels. Reference the key ones from the conspect (`![...](results/figures/....png)`) where they illustrate a section.

Because the `.py` must also work as a plain script, show results with `print(...)` or `display(...)` (import it: `from IPython.display import display`) rather than relying on a cell's bare last expression, which a script silently drops. If you change the code later, edit the `.py` and regenerate the notebook so the two never drift apart.

What to put in it:
1. Title cell: lesson name, video link, link to the conspect.
2. **Concepts from scratch** where the lesson teaches an algorithm or formula: small, readable implementations of what was explained, run on the video's own worked example, with outputs that match the numbers in the conspect (use `assert` for the key ones). This is what turns the notes into understanding.
3. **The video's code**: reproduce the code part of the lesson with the libraries and parameters it used, on the real-or-synthetic data. When a library API changed since the video, use the current API and add a one-line comment. If the video's library is abandoned or won't install on current Python, use the maintained equivalent and say so in a comment (e.g. `mlxtend.fpgrowth` for `pyfpgrowth`). If the video's parameter values can't be made out, pick a sensible one and note it. When the video's definition differs from the library's (strict `>` vs `>=`, counts vs fractions), keep the video's semantics in the from-scratch part and show how to map them onto the library call.
4. Cross-checks where cheap (from-scratch result == library result; two algorithms agree).
5. A short practical ending if the lesson implies one (e.g. using the model/rules for a prediction or recommendation).

Keep cells short with a markdown cell before each logical step explaining what and why. Install missing packages with `pip install` (tell the user which ones). The notebook must execute cleanly end to end — if a cell fails, fix the code and rerun; don't ship a notebook with errors. Glance at the outputs to confirm they make sense (e.g. the synthetic data actually produces the patterns the markdown claims).

## 6. Report

Tell the user briefly: the `core/` folder created and its files (as links, including the figures in `results/figures/`), whether the transcript was auto-generated, which data is real vs synthetic and how to swap in the real file, packages installed, and anything you couldn't recover from the video.
