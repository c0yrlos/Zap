export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work && mkdir -p data/warc/parts
python3 harvest/warc_stream.py data/warc/parts 50 --procs 26 --parallel 4 --seed 11 2>&1 | grep -v "^CC-MAIN" ; ls data/warc/parts | wc -l
