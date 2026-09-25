# private high-batch teacher server (loopback inside the job container only)
mkdir -p /job/cache /job/home
[ -e /job/home/.cache ] || ln -s /job/cache /job/home/.cache
RC=/home/user/ai/maintenance/20260919-upgrades/runtime-cache/qwen38-flash-next-sglang
rm -rf /job/cache/sglang; mkdir -p /job/cache/sglang/inductor
export SGLANG_CACHE_DIR=/job/cache/sglang TORCHINDUCTOR_CACHE_DIR=/job/cache/sglang/inductor
[ -d /job/cache/triton/cache ] || cp -r $RC/triton/. /job/cache/triton/ 2>/dev/null
[ -d /job/home/.tilelang ] || cp -r $RC/.tilelang /job/home/.tilelang 2>/dev/null
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/home/user/models/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/7b719225242aacd3dbd3f9407468c2ee9a9d2594
exec python3 -m sglang.launch_server --model-path $M --served-model-name qwen --tp 1 --trust-remote-code \
  --quantization modelopt_fp4 --fp4-gemm-backend flashinfer_cutlass --context-length 16384 \
  --max-total-tokens 131072 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.97 --page-size 64 \
  --chunked-prefill-size 8192 --ple-offload-embedding --linear-attn-prefill-backend triton \
  --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 --mamba-radix-cache-strategy extra_buffer \
  --mamba-track-interval 64 --max-mamba-cache-size 128 --max-running-requests 64 --cuda-graph-max-bs-decode 64 \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":16}' \
  --reasoning-parser auto --sampling-defaults model --host 127.0.0.1 --port 30020
