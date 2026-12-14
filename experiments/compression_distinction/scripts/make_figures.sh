#!/bin/bash
# Rebuild results/summary.csv and every figure from the saved results (CPU, about a minute).
set -e
python scripts/aggregate.py
python scripts/plot_story.py       # story_metrics: Wanda, prediction vs. world-model metrics
python scripts/plot_results.py     # core_metrics, detours: all methods
python scripts/plot_retrain.py     # retraining
python scripts/plot_maps_far.py    # maps_far_wanda
python scripts/plot_maps_zoom.py   # maps_zoom_wanda
