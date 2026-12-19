#!/usr/bin/env python3
"""Convert a percent-format .py script into a Jupyter notebook and (optionally) execute it.

Cell markers (same convention as VS Code / Jupytext "percent" format):
    # %%                -> starts a code cell
    # %% [markdown]     -> starts a markdown cell; every line in it must start with "# "
                           (or be exactly "#"), the prefix is stripped.

Usage:
    python py_to_ipynb.py lesson.py lesson.ipynb [--execute] [--run-script]

--execute     runs the notebook in place with `jupyter nbconvert` from the notebook's own
              folder, so relative paths such as data/ resolve the same way they will for
              the user; the notebook is saved with its outputs.
--run-script  also runs lesson.py as a plain script from its folder (MPLBACKEND=Agg, so
              plt.show() never opens a window) and saves everything it prints to
              results/script_output.txt next to it.
Exits non-zero if a notebook cell or the script raises.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

MARK = re.compile(r"^# %%(?:\s*\[(\w+)\])?\s*$")


def parse(src: str):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if not text.strip():
            return
        if kind == "markdown":
            text = "\n".join(re.sub(r"^# ?", "", l) if l.startswith("#") else l for l in text.splitlines())
            cells.append(nbf.v4.new_markdown_cell(text))
        else:
            cells.append(nbf.v4.new_code_cell(text))

    for line in src.splitlines():
        m = MARK.match(line)
        if m:
            flush()
            kind, buf = ("markdown" if m.group(1) == "markdown" else "code"), []
        else:
            if kind is None:  # content before the first marker becomes a code cell
                kind = "code"
            buf.append(line)
    flush()
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--run-script", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()

    nb = nbf.v4.new_notebook(
        cells=parse(Path(a.src).read_text(encoding="utf-8")),
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
    )
    dst = Path(a.dst).resolve()
    nbf.write(nb, dst)
    print(f"wrote {dst} ({len(nb.cells)} cells)")
    if a.execute:
        r = subprocess.run(
            ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
             f"--ExecutePreprocessor.timeout={a.timeout}", dst.name],
            cwd=dst.parent, capture_output=True, text=True,
        )
        # nbconvert colours tracebacks; strip ANSI codes so the failing cell + error are readable.
        sys.stderr.write(re.sub(r"\x1b\[[0-9;]*m", "", r.stderr)[-6000:])
        if r.returncode:
            sys.exit(r.returncode)
        print("notebook executed OK (saved with outputs)")
    if a.run_script:
        src = Path(a.src).resolve()
        out = src.parent / "results" / "script_output.txt"
        out.parent.mkdir(exist_ok=True)
        env = {**os.environ, "MPLBACKEND": "Agg"}
        r = subprocess.run([sys.executable, src.name], cwd=src.parent, env=env,
                           capture_output=True, text=True, timeout=a.timeout)
        out.write_text(r.stdout + (f"\n--- stderr ---\n{r.stderr}" if r.stderr.strip() else ""),
                       encoding="utf-8")
        if r.returncode:
            sys.stderr.write(r.stderr[-6000:])
            sys.exit(r.returncode)
        print(f"script ran OK, output saved to {out}")


if __name__ == "__main__":
    main()
