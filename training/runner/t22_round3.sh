# v2 data round: targeted real rare-class forms + more synthetic, labeled by the teacher (SGLang started by t04d)
export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work
for i in $(seq 600); do curl -sf http://127.0.0.1:30020/health >/dev/null && break; sleep 2; done
python3 label/select_rare.py data/final_sel data/label_rare --labeled data/label --labeled data/label5 --labeled data/label_synth
for q in data/label_rare/queue-*.jsonl; do python3 -u label/teacher.py $q data/label_rare/labels-all.jsonl --conc 64 | tail -2; done
python3 label/synth.py data/synth/parts 800 --conc 56 --seed 7 | tail -2
mkdir -p data/label_synth2
python3 label/select.py data/label_synth2 'data/synth/parts/part-synth-7.jsonl.gz' --labeled data/label_synth
for q in data/label_synth2/queue-*.jsonl; do python3 -u label/teacher.py $q data/label_synth2/labels-all.jsonl --conc 64 | tail -2; done
echo ROUND3 DONE
