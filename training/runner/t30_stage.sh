# Stage /job/export: hf/ (public model repo) + private/ (labeled data, teacher labels, logs) + project/ (code)
export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work
set -e
E=/job/export
rm -rf $E/hf $E/private $E/project; mkdir -p $E/hf/eval $E/hf/training $E/private $E/project
RUN=${RUN:-data/run2}
cp -r $RUN/export/. $E/hf/
cp card/zap_extract.py card/zap_infer.py $E/hf/
cp js/zap-extract.js js/zap-infer.js $E/hf/
cp $RUN/ft/eval_*.json $RUN/ft/val_metrics.json $RUN/export/export_parity.json $E/hf/eval/
cp data/ds2/data_stats.json $E/hf/eval/
rm -f $E/hf/val_metrics.json $E/hf/export_parity.json
cp card/README.md $E/hf/README.md
python3 - <<'PY'
import json
p = "/job/export/hf/tokenizer_config.json"; c = json.load(open(p))
for k in ("is_local", "local_files_only", "backend"):
    c.pop(k, None)
json.dump(c, open(p, "w"), indent=2)
p = "/job/export/hf/config.json"; c = json.load(open(p))
c["torch_dtype"] = "bfloat16"   # transformers 4.x reads torch_dtype, 5.x reads dtype
json.dump(c, open(p, "w"), indent=2)
PY
cp data/calib/*.jsonl $E/private/ 2>/dev/null || true
for d in zap harvest label train js card runner; do mkdir -p $E/hf/training/$d; cp -r $d/. $E/hf/training/$d/; done
find $E/hf/training -name '__pycache__' -prune -exec rm -rf {} +
rm -f $E/hf/training/card/README.md $E/hf/training/card/training_section.md
# private: final dataset + labels keyed by signature
tar -czf $E/private/zap-dataset.tar.gz -C data ds2/train.jsonl ds2/val.jsonl ds2/test.jsonl ds2/data_stats.json
python3 - <<'PY'
import gzip, json, sys
sys.path.insert(0, "/job/work")
from label.select import labeled_sigs
labs = labeled_sigs(["data/label", "data/label5", "data/label_synth", "data/label_rare", "data/label_synth2"])
with gzip.open("/job/export/private/teacher-labels-by-signature.jsonl.gz", "wt") as f:
    for sig, j in labs.items():
        f.write(json.dumps({"sig": sig, "form": j["form"], "fields": j["fields"], "raw": j.get("raw")}, ensure_ascii=False) + "\n")
print("labels", len(labs))
PY
cp -r data/synth/parts $E/private/synth-parts
cp -r /job/logs/tasks $E/private/task-logs
cp -r zap harvest label train js card runner $E/project/
find $E -name '__pycache__' -prune -exec rm -rf {} +
find $E -type l -print
du -sh $E/*
