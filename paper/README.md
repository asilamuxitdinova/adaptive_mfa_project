# Project paper

`main.tex` is the project report in IEEE conference format, with `references.bib` and the figures in `figures/`
(copied from `results/`). `main.pdf` is the compiled version.

Authors: Muxitdinova Asila, Ravshanova Sogdiana, Sayfiddinov Doniyor (Cyber Security Faculty, Computer Science
Department, New Uzbekistan University).

**Compile** (needs a LaTeX installation with the IEEEtran class, e.g. `texlive-publishers`; it is installed on the
project server, not on the laptop):

```bash
latexmk -pdf main.tex        # creates main.pdf; latexmk -c removes the temporary files
```

From the laptop, compiling on the server:

```bash
ssh kronk 'rm -rf ~/paper_build && mkdir -p ~/paper_build/figures'
scp paper/main.tex paper/references.bib kronk:~/paper_build/ && scp paper/figures/*.png kronk:~/paper_build/figures/
ssh kronk 'cd ~/paper_build && latexmk -pdf -interaction=nonstopmode main.tex' && scp kronk:~/paper_build/main.pdf paper/
```

If results change, copy the updated charts from `results/` into `figures/` and update the numbers in the text.
