export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work && mkdir -p data/cc/parts
python3 harvest/polite_harvest.py data/cc/parts 250000 --rate 10 --max-rate 25 --conc 24 --procs 12
