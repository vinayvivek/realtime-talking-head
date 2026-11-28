# Track B - real-time talking head. `make run` is the single end-to-end command.
PY      := .venv/bin/python
ENV     := PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LORA    ?= ckpt/E4a/lora_best.pt
DECODER ?= taesd
IDLE_MODE ?= real

.PHONY: setup weights sample-data sample-data-all data cache train eval stream serve test run preflight

NEED_GB ?= 3.2
preflight:        ## refuse to start a GPU job if the GPU lacks free memory for it (sharing with OBS etc. is fine)
	@$(PY) scripts/gpu_preflight.py --need-gb $(NEED_GB)

# training peaks at 3.6 GB + CUDA context
train: NEED_GB = 4.2

setup:            ## python env (uv) + isolated SyncNet eval env
	uv sync
	uv venv -q --python 3.10 .venv-eval
	uv pip install -q --python .venv-eval/bin/python --index-url https://download.pytorch.org/whl/cu121 torch==2.4.1 torchvision==0.19.1
	uv pip install -q --python .venv-eval/bin/python numpy==1.26.4 scipy==1.13.1 opencv-python==4.9.0.80 scenedetect==0.6.4 python_speech_features==0.6 tqdm
	bash scripts/setup_third_party.sh

weights:          ## model weights from official sources
	$(PY) scripts/download_weights.py

sample-data:      ## download my 3 recordings (GitHub release data-v1) into data/raw/, verify checksums
	scripts/fetch_sample_data.sh

sample-data-all:  ## + processed data, training cache, all experiment outputs (skip data/cache/train)
	scripts/fetch_sample_data.sh --all

data:             ## ingest raw phone videos -> 720x720 25 fps canvas, 16 kHz audio (D2), face tracks, manifest
	$(ENV) $(PY) -m talkinghead.data.ingest
	$(ENV) $(PY) -m talkinghead.data.faces
	$(PY) scripts/make_manifest.py

cache: preflight            ## frozen-network features for training
	$(ENV) $(PY) -m talkinghead.train.cache

train: preflight            ## person-specific LoRA (E4a recipe)
	$(ENV) $(PY) -m talkinghead.train.train_lora --run-id $(RUN_ID)

eval: preflight             ## render + evaluate one registry experiment, e.g. make eval EXP=E3b
	$(ENV) $(PY) scripts/run_experiment.py --from-registry $(EXP)

stream: preflight           ## streaming benchmark (TTFF / sustained FPS / latency) on the 30 s test clip
	$(ENV) $(PY) -m talkinghead.stream.bench --decoder $(DECODER) --lora $(LORA) --chunk-ms 100 --lookahead-ms 120 --repeats 5 --out outputs/stream/test_a.mp4

serve: preflight            ## WebSocket demo at http://127.0.0.1:8000
	$(ENV) $(PY) -m talkinghead.stream.server --decoder $(DECODER) --lora $(LORA) --idle-mode $(IDLE_MODE)

test:
	$(ENV) .venv/bin/pytest -q tests

run: preflight              ## single command: final 30 s clip (offline) + streaming benchmark with the final model
	$(ENV) $(PY) -m talkinghead.infer.offline --audio-split test_a --mode avatar --decoder $(DECODER) --lora $(LORA) --out outputs/final/test_a_30s.mp4
	@$(MAKE) --no-print-directory stream
