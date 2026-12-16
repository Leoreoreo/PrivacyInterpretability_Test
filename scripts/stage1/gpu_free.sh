#!/usr/bin/env bash
# Exit 0 when the GPU is free (waits up to 3 minutes for our own last process to let go of it); otherwise report who uses it and exit 1.
for i in $(seq 36); do
  [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ] && exit 0
  sleep 5
done
echo "GPU_BUSY: the GPU is in use by:"
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user=,pid=,etime=,args= -p "$p" | cut -c1-200; done
exit 1
