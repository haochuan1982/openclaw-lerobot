```
git clone https://github.com/haochuan1982/openclaw-lerobot.git
cd openclaw-lerobot
cp Qwen3-Coder-30B-A3B-Instruct-int4-ov docker_volumes/ovms/models/OpenVINO/
source .env
docker compose -f docker-compose-openclaw.yml up -d

sudo apt-get install gcc
curl -fsSL -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh
source  ~/.bashrc
conda create -y -n openclaw-physicalai python=3.12
conda activate openclaw-physicalai
conda install mamba -y
mamba install -c conda-forge pinocchio pinocchio-python libpinocchio -y
pip instal -r docker_volumes/openclaw/.openclaw/workspace/skills/act-pickup/requirements.txt

cd docker_volumes/openclaw/.openclaw/workspace/skills/act-pickup
/home/ptl/miniforge3/bin/conda run --no-capture-output -n openclaw-physicalai python -u scripts/soarm_api.py
```
