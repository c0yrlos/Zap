export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work && mkdir -p data/cc
python3 harvest/cc_candidates.py data/cc/cand.jsonl 16000 2026 > /job/logs/tasks/cand.log 2>&1
tail -3 /job/logs/tasks/cand.log
wc -l data/cc/cand.jsonl || exit 1
python3 harvest/fetch_extract.py data/cc/cand.jsonl data/cc/forms 28 6 > /job/logs/tasks/fetch.log 2>&1
tail -3 /job/logs/tasks/fetch.log
du -sh data/cc
