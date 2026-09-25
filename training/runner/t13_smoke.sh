export PYTHONPATH=/job/work/pylib:/job/work ZAP_DEVICE=cpu OMP_NUM_THREADS=8
cd /job/work && rm -rf data/smoke && mkdir -p data/smoke
python3 train/build_data.py data/label data/smoke 'data/warc/parts/part-00[0-2]*.jsonl.gz' --labels data/label 2>&1 
python3 train/zaptrain.py tokenizer data/smoke
python3 train/zaptrain.py mlm data/smoke data/smoke/mlm --epochs 1 --bs 32 --max-steps 30 --limit 5000
python3 train/zaptrain.py ft data/smoke data/smoke/ft --init data/smoke/mlm --epochs 1 --bs 16 --max-steps 60 --lr 5e-4
python3 train/zaptrain.py eval data/smoke data/smoke/ft --split val --dtype float32 --limit 300 2>&1 | head -60
