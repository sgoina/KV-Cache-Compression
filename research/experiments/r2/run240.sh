# run240.sh   balanced batches of the 720-item set after the session loss (LOG R2-122): question after decompression, real files, KL for every item; resumes; stop: touch /content/stop720
cd /content; PY=/content/venv/bin/python; M=$(ls -d /root/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/* | head -1); export KV_BENCH=/content/bench/benchmark PYTHONPATH=/content/r2 PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
part() { for n in $3; do c=$n; [ $n = bf16 ] || c=/content/anch/$n; [ -f stop720 ] && exit; $PY -u r2/anchor_eval.py $M suite720.jsonl $1 anchor_out $2 $c; done; echo "PART FINISHED $1 $2 $TOKENS $(date)"; }
short() { export TOKENS=0-9500 CHUNK=1536; unset GPU_MEM CPU_MEM; }; long() { export TOKENS=9500-1000000 CHUNK=512 GPU_MEM=12GiB CPU_MEM=30GiB; }
KEY="bf16 v6_820 1328 783 V26X 579"
short; part 240 doc "$KEY v6_625h"; long; part 72 doc "bf16 v6_820 1328 783"; short; part 72 full "bf16 v6_820 1328 783"; part 240 doc "v6_1070 503 U3p"; part 480 doc "$KEY"; long; part 240 doc "bf16 v6_820 1328"; short; part 720 doc "bf16 v6_820 1328 783"; echo "RUN240 FINISHED"
