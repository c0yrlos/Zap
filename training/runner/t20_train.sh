# Final: stop the teacher, build the dataset, train Zap (bf16 autocast), evaluate, export.
export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work
set -x
pkill -f t16_synth.sh; pkill -f t17_label.sh; pkill -INT -f label/teacher.py; sleep 8
pkill -f sglang.launch_server; sleep 25; nvidia-smi --query-gpu=memory.used --format=csv
wc -l data/label/labels-all.jsonl data/label5/labels-all.jsonl data/label_synth/labels-all.jsonl
python3 label/select.py data/final_sel 'data/warc5/parts/*.jsonl.gz' 'data/synth/parts/*.jsonl.gz' --labeled data/label --labeled data/label5 --labeled data/label_synth
rm -f data/final_sel/queue-*.jsonl
python3 train/build_data.py data/final_sel data/ds 'data/warc5/parts/*.jsonl.gz' 'data/synth/parts/*.jsonl.gz' --labels data/label --labels data/label5 --labels data/label_synth
python3 train/zaptrain.py tokenizer data/ds
python3 train/zaptrain.py mlm data/ds data/run1/mlm --epochs 3 --bs 256 --lr 5e-4 --max-tokens 65536
python3 train/zaptrain.py ft data/ds data/run1/ft --init data/run1/mlm --epochs 4 --bs 128 --lr 2e-4
for dt in bfloat16 float32; do python3 train/zaptrain.py eval data/ds data/run1/ft --split test --dtype $dt; done
python3 train/zaptrain.py eval data/ds data/run1/ft --split val --dtype bfloat16 | head -12
python3 train/export.py data/run1/ft data/ds data/run1/export
