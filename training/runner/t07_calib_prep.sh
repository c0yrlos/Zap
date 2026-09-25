export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work && mkdir -p data/calib
python3 label/prep_calib.py 'data/pilot/forms/*.jsonl.gz' data/calib/calib.jsonl
