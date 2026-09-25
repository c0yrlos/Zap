export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work
pkill -f t15_label5.sh; pkill -INT -f "label/teacher.py data/label5/queue"; sleep 8
wc -l data/label5/labels-all.jsonl
python3 label/synth.py data/synth/parts 1600 --conc 56 --seed 5
mkdir -p data/label_synth
python3 label/select.py data/label_synth 'data/synth/parts/*.jsonl.gz'
for q in data/label_synth/queue-*.jsonl; do python3 -u label/teacher.py $q data/label_synth/labels-all.jsonl --conc 64; done
for q in data/label5/queue-*.jsonl; do python3 -u label/teacher.py $q data/label5/labels-all.jsonl --conc 64; done
