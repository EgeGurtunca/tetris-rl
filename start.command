#!/bin/bash
# Double-click to run train.py with the settings at the top of it (Mac).
cd "$(dirname "$0")"
.venv/bin/python train.py
read -p "Press Enter to close"
