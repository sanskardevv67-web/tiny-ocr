#!/data/data/com.termux/files/usr/bin/bash
# Reproduce the entire project from an empty checkout, on the phone.
#
#   bash run_all.sh                    # Devanagari, 20 epochs
#   bash run_all.sh --script kana      # Hiragana + Katakana, 20 epochs
#   bash run_all.sh --epochs 10
#
set -e
cd "$(dirname "$0")"

SCRIPT=devanagari
EPOCHS=20
while [ $# -gt 0 ]; do
  case "$1" in
    --script)  SCRIPT="$2"; shift 2 ;;
    --epochs)  EPOCHS="$2"; shift 2 ;;
    [0-9]*)    EPOCHS="$1"; shift ;;   # legacy form: run_all.sh 20
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Devanagari keeps the original filenames so existing checkpoints and the
# published numbers stay reproducible; other scripts are prefixed.
if [ "$SCRIPT" = "devanagari" ]; then
  P=""
  OUT="results"
else
  P="${SCRIPT}_"
  OUT="results_${SCRIPT}"
fi

echo "== 1/6  gradient verification =="
python3 tests/gradcheck.py

echo
echo "== 2/6  building datasets (${SCRIPT}) =="
python3 data/make_dataset.py --script "$SCRIPT" --preset train  --per-class 160 --out "data/${P}train.npz"
python3 data/make_dataset.py --script "$SCRIPT" --preset train  --per-class 40  --seed 999 --out "data/${P}val.npz"
python3 data/make_dataset.py --script "$SCRIPT" --preset id     --per-class 40  --out "data/${P}test_id.npz"
python3 data/make_dataset.py --script "$SCRIPT" --preset font   --per-class 40  --out "data/${P}test_font.npz"
python3 data/make_dataset.py --script "$SCRIPT" --preset weight --per-class 40  --out "data/${P}test_weight.npz"
python3 data/make_dataset.py --script "$SCRIPT" --preset id     --per-class 40  --clean --seed 7 --out "data/${P}test_clean.npz"

echo
echo "== 3/6  training (${EPOCHS} epochs) =="
mkdir -p "$OUT"
python3 model/train.py --data "data/${P}train.npz" --val "data/${P}val.npz" \
        --epochs "$EPOCHS" --batch 64 --lr 1e-3 --out "${OUT}/weights.npz"

echo
echo "== 4/6  evaluation =="
python3 model/evaluate.py --script "$SCRIPT" --weights "${OUT}/weights.npz" --out "$OUT" \
        --data "data/${P}test_id.npz" "data/${P}test_font.npz" \
               "data/${P}test_weight.npz" "data/${P}test_clean.npz"

echo
echo "== 5/6  on-device latency =="
python3 deploy/infer.py --script "$SCRIPT" --weights "${OUT}/weights.npz" --benchmark

echo
echo "== 6/6  done =="
echo "results: ${OUT}/summary.md"
