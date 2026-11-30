#!/data/data/com.termux/files/usr/bin/bash
# Reproduce the entire project from an empty checkout, on the phone.
# Usage: bash run_all.sh [epochs]
set -e

EPOCHS="${1:-20}"
cd "$(dirname "$0")"

echo "== 1/6  gradient verification =="
python3 tests/gradcheck.py

echo
echo "== 2/6  building datasets =="
python3 data/make_dataset.py --preset train  --per-class 160 --out data/train.npz
python3 data/make_dataset.py --preset train  --per-class 40  --seed 999 --out data/val.npz
python3 data/make_dataset.py --preset id     --per-class 40  --out data/test_id.npz
python3 data/make_dataset.py --preset font   --per-class 40  --out data/test_font.npz
python3 data/make_dataset.py --preset weight --per-class 40  --out data/test_weight.npz
python3 data/make_dataset.py --preset id     --per-class 40  --clean --seed 7 --out data/test_clean.npz

echo
echo "== 3/6  training (${EPOCHS} epochs) =="
mkdir -p results
python3 model/train.py --data data/train.npz --val data/val.npz \
        --epochs "$EPOCHS" --batch 64 --lr 1e-3 --out results/weights.npz

echo
echo "== 4/6  evaluation =="
python3 model/evaluate.py --weights results/weights.npz \
        --data data/test_id.npz data/test_font.npz data/test_weight.npz \
               data/test_clean.npz

echo
echo "== 5/6  on-device latency =="
python3 deploy/infer.py --weights results/weights.npz --benchmark

echo
echo "== 6/6  done =="
echo "results: results/summary.md"
