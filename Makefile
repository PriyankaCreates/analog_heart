PY ?= python3

.PHONY: install test data train sweeps figures headline paper synthetic all

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

data:              ## PTB-XL 1.0.3, 100 Hz records (~0.5 GB) from PhysioNet's open-data mirror, checksummed
	$(PY) scripts/download_data.py

train:             ## 4 training recipes x 5 seeds (CPU, ~1 h on 4 cores)
	$(PY) scripts/train_models.py

sweeps:            ## put every model on simulated analog chips (~40 min on 4 cores)
	$(PY) scripts/run_sweeps.py

figures:
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_headline.py

paper:             ## research note -> paper/research_note.pdf (needs pandoc + a LaTeX install)
	cd paper && pandoc research_note.md -o research_note.pdf --resource-path=.:.. \
		--pdf-engine=pdflatex -V documentclass=article -V fontsize=11pt \
		-V geometry:margin=1in -M author-meta="Priyanka Banik" -H preamble.tex

synthetic:         ## 1-minute end-to-end dry run on synthetic ECGs, no download
	ANALOGHEART_MODEL_DIR=models $(PY) scripts/train_models.py --source synthetic --seeds 1 --epochs 2
	$(PY) scripts/run_sweeps.py --source synthetic --chips 2
	$(PY) scripts/make_figures.py --source synthetic

all: test data train sweeps figures
