export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work && mkdir -p data/warc5/parts && cp data/warc/warc.paths data/warc5/warc.paths
python3 harvest/warc_stream.py data/warc5/parts 64 --procs 20 --parallel 4 --seed 11 2>&1 | grep -v "^CC-MAIN"
