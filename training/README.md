# Training on Runpod

nnDetection needs Python 3.8, PyTorch 1.11 and its own compiled CUDA ops, which don't run on recent GPUs
such as Blackwell. So training happens on rented Ampere GPUs on Runpod, using nnDetection's own base
image, `nvcr.io/nvidia/pytorch:21.11-py3`, and `setup_pod.sh` to repeat the steps of its Dockerfile.

## Pieces

- **Network volume** `pneuma`: 50 GB in data centre `CA-MTL-1`, mounted at `/workspace`. It outlives pods.
  - `/workspace/src/nnDetection`: nnDetection, pinned to commit `97a58f3`
  - `/workspace/pneuma`: this repo
  - `/workspace/nndet/data`, `/workspace/nndet/models`: nnDetection's `det_data` and `det_models`
- **Pod**: 1× RTX A5000 (A40 if none are free), Secure Cloud, 30 GB container disk. Its own disk is wiped
  when it's deleted, so everything worth keeping goes under `/workspace`.

## Commands (from the Mac, with `runpodctl` set up)

Create the volume once:

```bash
runpodctl network-volume create --name pneuma --size 50 --data-center-id CA-MTL-1
```

Start a pod on it (put the volume's id from `runpodctl network-volume list` in `VOLUME_ID`):

```bash
runpodctl pod create --name pneuma-nndet \
  --image nvcr.io/nvidia/pytorch:21.11-py3 \
  --gpu-id "NVIDIA RTX A5000" --cloud-type SECURE --data-center-ids CA-MTL-1 \
  --network-volume-id "$VOLUME_ID" --container-disk-in-gb 30 --ports 22/tcp \
  --env '{"det_data":"/workspace/nndet/data","det_models":"/workspace/nndet/models","OMP_NUM_THREADS":"1","det_num_threads":"6","TORCH_CUDA_ARCH_LIST":"8.6"}' \
  --docker-args "bash -c 'apt update; DEBIAN_FRONTEND=noninteractive apt-get install openssh-server -y; mkdir -p ~/.ssh; cd ~/.ssh; chmod 700 ~/.ssh; echo \"\$PUBLIC_KEY\" >> authorized_keys; chmod 600 authorized_keys; service ssh start; sleep infinity'"
```

The NVIDIA image has no SSH server, so the start command (Runpod's documented one) installs it and then
keeps the container alive with `sleep infinity`.

Then, on the pod (connect with `runpodctl ssh info <pod id>`):

```bash
git clone https://github.com/tarunnn65/pneuma /workspace/pneuma || git -C /workspace/pneuma pull
bash /workspace/pneuma/training/setup_pod.sh
```

It ends with nnDetection's own install test, `import torch; import nndet._C; import nndet`, and prints
"nnDetection import test: PASSED".

## Costs: stop what you're not using

- A running pod bills by the hour (A5000 $0.27/h) whether it's working or idle.
- A stopped pod still bills for its disk; delete pods rather than leaving them stopped.
- The network volume bills $0.07/GB/month (50 GB = $3.50/month) until it's deleted.
