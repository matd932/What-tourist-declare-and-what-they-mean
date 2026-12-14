.PHONY: all data split train predict results synthetic test lint clean

# Baseline pipeline on Flash Eurobarometer 499: demographics-only baseline, countries held out.
# Needs the licensed GESIS file in data/raw/ZA7807.sav (see data/README.md).

all: results            # whole chain, stages 1-5

data:                   ## 1. ingest Eurobarometer 499 and build the baseline table
	python -m src.data

split: data             ## 2. out-of-country split (10 folds of whole countries)
	python -m src.split

train: split            ## 3. fit the baseline model
	python -m src.train

predict: train          ## 4. predict the held-out countries
	python -m src.predict

results: predict        ## 5. results tables, error figure, model card
	python -m src.results
	python -m src.model_card

# Same five stages on generated data, without the licensed file. The numbers say nothing about the thesis.
synthetic:
	python -m src.synthetic
	SYNTHETIC=1 $(MAKE) all

test:
	pytest -v

lint:
	ruff check .

clean:                  # generated files only; never the raw data
	rm -rf data/processed models results
