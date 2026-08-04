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
conda activate lerobot
pip install 'lerobot[feetech]'
conda install mamba -y
mamba install -c conda-forge pinocchio pinocchio-python libpinocchio -y
pip instal -r docker_volumes/openclaw/.openclaw/workspace/skills/act-pickup/requirements.txt

cd ~/workspace/openclaw-lerobot/docker_volumes/openclaw/.openclaw/workspace/skills/act-pickup
/home/ptl/miniforge3/bin/conda run -n lerobot python scripts/soarm_api.py
```
