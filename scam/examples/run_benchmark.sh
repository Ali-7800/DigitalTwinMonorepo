#!/bin/bash
# Shell script to run benchmark_threshold.py

# Activate virtual environment if it exists
if [ -d "../.venv" ]; then
    source ../.venv/bin/activate
fi

# Run the benchmark script
# Example usage:
# ./run_benchmark.sh /path/to/data1.pkl /path/to/data2.pkl
python benchmark_threshold.py /Users/skim0119/Downloads/data.dat

