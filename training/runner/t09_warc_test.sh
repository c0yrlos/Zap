export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work && mkdir -p data/warc/parts
python3 harvest/warc_stream.py data/warc/parts 2 --procs 16 --parallel 2 --seed 11
