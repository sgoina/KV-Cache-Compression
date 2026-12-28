# anchor_run.sh COUNT   both timings, short items first, then 16K with part of the model in RAM; one process per candidate; resumes
cd /content; PY=/content/venv/bin/python; M=$(ls -d /root/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/* | head -1); export KV_BENCH=/content/bench/benchmark PYTHONPATH=/content/r2 PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
ALL="bf16 v6_820 v6_625 1328 783 579 V26X U3p 503 344 79 247 508 v6_1070"
part() { for n in $ALL; do c=$n; [ $n = bf16 ] || c=/content/anch/$n; $PY -u r2/anchor_eval.py $M anchor_suite.jsonl $1 anchor_out $2 $c; done; echo "PART FINISHED $1 $2 $TOKENS $(date)"; }
for t in doc full; do TOKENS=0-9500 CHUNK=1536; export TOKENS CHUNK; unset GPU_MEM CPU_MEM; part $1 $t; done
for t in doc full; do TOKENS=9500-1000000 CHUNK=512 GPU_MEM=12GiB CPU_MEM=30GiB; export TOKENS CHUNK GPU_MEM CPU_MEM; part $1 $t; done
echo "ANCHOR FINISHED"
