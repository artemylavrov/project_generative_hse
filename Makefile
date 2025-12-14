.PHONY: install download-all download-gefcom2014 download-elia clean train notebook test lint format

# ============================================================================
# INSTALLATION
# ============================================================================

install:
	poetry install

# ============================================================================
# DATA DOWNLOAD
# ============================================================================

DATA_DIR := data/raw
GEFCOM_URL := https://www.sciencedirect.com/science/article/pii/S0169207016000133
GEFCOM_SUPPLEMENTARY := https://ars.els-cdn.com/content/image/1-s2.0-S0169207016000133-mmc1.zip

download-all: download-gefcom2014 download-elia
	@echo "All datasets downloaded successfully!"

download-gefcom2014:
	@echo "Downloading GEFCom2014 Wind Power Dataset..."
	@mkdir -p $(DATA_DIR)/gefcom2014
	@curl -L -o $(DATA_DIR)/gefcom2014/gefcom2014_wind.zip "$(GEFCOM_SUPPLEMENTARY)" || \
		(echo "Note: Direct download may require manual authentication."; \
		 echo "Please download from: $(GEFCOM_URL)"; \
		 echo "Place the supplementary material zip in $(DATA_DIR)/gefcom2014/")
	@if [ -f $(DATA_DIR)/gefcom2014/gefcom2014_wind.zip ]; then \
		cd $(DATA_DIR)/gefcom2014 && unzip -o gefcom2014_wind.zip || true; \
	fi
	@echo "GEFCom2014 dataset ready in $(DATA_DIR)/gefcom2014/"

download-elia:
	@echo "Downloading Elia Belgium Wind/Solar Data..."
	@mkdir -p $(DATA_DIR)/elia
	@poetry run python -c "\
import sys; sys.path.insert(0, '.'); \
from src.data.elia_loader import download_elia_data; \
download_elia_data('$(DATA_DIR)/elia')"
	@echo "Elia dataset ready in $(DATA_DIR)/elia/"

prepare-data:
	@echo "Preparing and preprocessing data..."
	@poetry run python -c "\
import sys; sys.path.insert(0, '.'); \
from src.data.data_processor import prepare_all_datasets; \
prepare_all_datasets()"
	@echo "Data preparation complete!"

# ============================================================================
# TRAINING
# ============================================================================

train:
	@echo "Training ScenGAN model..."
	@poetry run python -m src.training.train_scengan

train-gefcom:
	@echo "Training on GEFCom2014 dataset..."
	@poetry run python -m src.training.train_scengan --dataset gefcom2014

train-elia:
	@echo "Training on Elia dataset..."
	@poetry run python -m src.training.train_scengan --dataset elia

# ============================================================================
# EVALUATION
# ============================================================================

evaluate:
	@echo "Evaluating model..."
	@poetry run python -m src.training.evaluate

# ============================================================================
# NOTEBOOK
# ============================================================================

notebook:
	@echo "Starting Jupyter notebook..."
	@poetry run jupyter notebook notebooks/

# ============================================================================
# TESTING & CODE QUALITY
# ============================================================================

test:
	@poetry run pytest tests/ -v

lint:
	@poetry run flake8 src/ tests/
	@poetry run mypy src/

format:
	@poetry run black src/ tests/ notebooks/
	@poetry run isort src/ tests/

# ============================================================================
# CLEANUP
# ============================================================================

clean:
	@rm -rf data/raw/*
	@rm -rf data/processed/*
	@rm -rf __pycache__ .pytest_cache .mypy_cache
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@echo "Cleaned up data and cache directories"

clean-models:
	@rm -rf models/checkpoints/*
	@echo "Cleaned up model checkpoints"
