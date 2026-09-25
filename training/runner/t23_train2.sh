export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work
set -x
pkill -INT -f label/teacher.py; sleep 5; pkill -f sglang.launch_server; sleep 25
L="--labeled data/label --labeled data/label5 --labeled data/label_synth --labeled data/label_rare --labeled data/label_synth2"
python3 label/select.py data/final_sel2 'data/warc5/parts/*.jsonl.gz' 'data/synth/parts/*.jsonl.gz' $L
rm -f data/final_sel2/queue-*.jsonl
python3 train/build_data.py data/final_sel2 data/ds2 'data/warc5/parts/*.jsonl.gz' 'data/synth/parts/*.jsonl.gz' ${L//--labeled/--labels}
cp -r data/ds/tokenizer data/ds2/tokenizer
python3 train/zaptrain.py ft data/ds2 data/run2/ft --init data/run1/mlm --epochs 6 --bs 128 --lr 2e-4 --oversample 3
for dt in bfloat16 float32; do python3 train/zaptrain.py eval data/ds2 data/run2/ft --split test --dtype $dt | head -8; done
python3 train/zaptrain.py eval data/ds2 data/run2/ft --split val --dtype bfloat16 | head -8
# v1 on the v2 test set for a like-for-like comparison
python3 train/zaptrain.py eval data/ds2 data/run1/ft --split test --dtype bfloat16 | head -3
python3 train/export.py data/run2/ft data/ds2 data/run2/export
