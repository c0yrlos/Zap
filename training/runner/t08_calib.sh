export PYTHONPATH=/job/work/pylib:/job/work
cd /job/work
curl -s http://127.0.0.1:30020/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"qwen","messages":[{"role":"user","content":"Say OK"}],"max_tokens":5,"chat_template_kwargs":{"enable_thinking":false}}'; echo
python3 label/teacher.py data/calib/calib.jsonl data/calib/teacher_maskac.jsonl --conc 64 --mask-ac
python3 label/teacher.py data/calib/calib.jsonl data/calib/teacher_full.jsonl --conc 64
