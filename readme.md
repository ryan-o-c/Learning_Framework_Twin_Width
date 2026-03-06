# Graph Classification and Solver Framework

## Overview
This repository contains two main components:
1. **Classifier**: Machine learning models for graph classification
2. **Solver**: A branch-and-bound solver implementation for graph problems

## Classifier Module
### File Structure
- `extract_feature.py` files (one per dataset)
- Corresponding `.ipynb` Jupyter notebooks
- Generated `.pkl` (Pickle) files

### Workflow
1. **Feature Extraction**:
   - Run `extract_feature.py` scripts (either directly or via notebooks)
   - Generates `.pkl` files containing complete datasets with features and labels
   - Scripts contain all feature calculation logic

2. **Model Training**:
   - Notebooks read the `.pkl` files
   - Contain implementation for training various ML models

## Solver Module
### Core Components
- `cython_bnb_solver.py`: Primary solver implementation (PQ-based)
  - Note: "bnb" in filename does not refer to branch-and-bound! This is PQ-based solver described in the paper
  - Compile into Cython binary for better performance

- `run_large_experiment.py`: Main driver script
  - Handles graph input to solver
  - Manages results aggregation

### Additional Files
- Support/utility scripts for debugging and verification
- These are not part of the core solver implementation

## Usage Notes
1. For classification:
   - Start with the dataset-specific `.ipynb` notebooks
   - Refer to `extract_feature.py` for feature engineering details

2. For solver:
   - Main entry point is `run_large_experiment.py`
   - `cython_bnb_solver.py` contains core algorithm implementation
