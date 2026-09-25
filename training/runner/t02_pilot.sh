export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work && mkdir -p data/pilot
python3 harvest/cc_candidates.py data/pilot/cand.jsonl 200 99 2>&1 | tail -3
wc -l data/pilot/cand.jsonl
head -3000 data/pilot/cand.jsonl > data/pilot/cand3k.jsonl
python3 harvest/fetch_extract.py data/pilot/cand3k.jsonl data/pilot/forms 28 4 2>&1 | tail -5
