export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work
pkill -f t11_label.sh; pkill -INT -f "label/teacher.py data/label/queue"; sleep 5
wc -l data/label/labels-all.jsonl
mkdir -p data/label5
python3 label/select.py data/label5 'data/warc5/parts/*.jsonl.gz' --labeled data/label
for q in data/label5/queue-*.jsonl; do
  python3 -u label/teacher.py $q data/label5/labels-all.jsonl --conc 64
done
