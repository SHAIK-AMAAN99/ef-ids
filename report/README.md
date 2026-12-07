# EF-IDS major project report

Compile from this directory with XeLaTeX to resolve the contents, lists and cross-references.

~~~powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
~~~

The source also builds with Tectonic. The report uses the original A4 margins, Times New Roman and institutional front matter. The bibliography uses the original LaTeX entries.

From the repository root, regenerate the quantitative macros, tables and vector plots from the archived evidence.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.make_results --check
.\.venv\Scripts\python.exe -m scripts.make_major_report
~~~

The generator checks the evaluation and bundle identities, recomputes classification measures from the archived confusion counts through the project's verifier, and writes only to this report directory. The architecture and workflow diagrams are TikZ sources in `figures/`. The compiled report is at `../output/pdf/EF-IDS_Major_Project_Report.pdf`.

The two dashboard captures are stored as `figures/dashboard_normal.png` and `figures/dashboard_attack.png`. Chapter 5 places them on landscape A4 pages with captions based on the displayed predictions. Their comparison with the archived HTTP results is documented in `SCREENSHOT_VERIFICATION.md`. Approved calendar periods go in Table 3.3 in `chapters/chapter3_design.tex`.
