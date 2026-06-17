eval "$(micromamba shell hook --shell bash)"

micromamba activate base

echo "---"
echo "Now using torchrun from: $(which torchrun)"
echo "---"

if [ "$#" -lt 2 ]; then
    echo "ERROR: Missing arguments."
    echo "Usage: bash $0 <number_of_gpus> <port_number>"
    exit 1
fi

GPU_COUNT=$1
PORT=$2
shift 2

cleanup() {
    echo "Caught signal. Cleaning up..."
    pkill -P $$ 
    wait  
    echo "Cleanup done."
    exit 1
}

trap cleanup SIGINT SIGTERM SIGQUIT

torchrun --nnodes=1 --nproc_per_node=${GPU_COUNT} --rdzv_backend=c10d --rdzv_endpoint=localhost:${PORT} train_lsircm.py \
    --data="/mnt/data10/maoyujie/SR/pickled_datasets_aligned/val_10000.pkl" \
    --val_data="/mnt/data10/maoyujie/SR/pickled_datasets_aligned/val_10000.pkl" \
    --outdir="phase2_lsircm_result" \
    --mae_ckpt="/mnt/data10/maoyujie/SR/diffusionsr/dsscmae2lsircm/results_phase1b/dsscmae-phase1b-vitbase128/checkpoints/0000100.pt" \
    --lr_rampup_kimg=50 \
    --cond=1 \
    --tick=50 \
    --arch="adm" \
    --sequence_length=256 \
    --embed_dim=128 \
    --eval_every=2 \
    --duration=4.8 \
    --batch=16 \
    --lr=1e-4 \
    --sample_every=2 \
    --lr_channels=128 \
    --tf32=1 \
    --lambda_consistency=0.01 \
    --workers=1 \
    "$@"

RET=$? 
trap - SIGINT SIGTERM SIGQUIT
exit $RET