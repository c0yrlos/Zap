cd /job/work
rm -rf /job/work/.venv
pip install -q --no-deps --target /job/work/pylib selectolax onnx onnxruntime onnxscript onnx_ir coloredlogs humanfriendly flatbuffers 2>&1 | tail -3
export PYTHONPATH=/job/work/pylib
python3 -c "
import selectolax, onnx, onnxruntime, onnxscript, aiohttp, torch, numpy, lxml, tokenizers, transformers
print('ok', torch.__version__, numpy.__version__, onnx.__version__, onnxruntime.__version__, torch.cuda.is_available())
"
