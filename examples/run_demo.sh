#!/usr/bin/env bash
set -euo pipefail
md-cvae synthetic --output data/demo.h5 --frames 120 --atoms 21
md-cvae train --input data/demo.h5 --output runs/demo --epochs 4
md-cvae plot --run runs/demo
