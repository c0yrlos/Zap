export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work && mkdir -p data/label
python3 label/select.py data/label 'data/pilot/forms/*.jsonl.gz' 'data/warc/parts/*.jsonl.gz' 'data/cc/parts/*.jsonl.gz'
for q in data/label/queue-*.jsonl; do
  python3 label/teacher.py $q data/label/labels-all.jsonl --conc 64 2>&1 | grep -v "^\s*$"
done
