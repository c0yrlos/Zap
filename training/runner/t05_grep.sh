env | grep -i "cache\|sglang" | head -20
grep -rn "\.cache/sglang\|inductor" /sgl-workspace/sglang/python/sglang/srt --include=*.py | grep -i "cache_dir\|environ\|getenv\|expanduser\|/root" | head -20
grep -rn "root/.cache" /sgl-workspace/sglang/python/sglang/srt --include=*.py | head
