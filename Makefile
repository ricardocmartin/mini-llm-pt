.PHONY: setup prepare train-cuda train-mps eval sample clean

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt || true

prepare:
	bash scripts/prepare_data.sh

train-cuda:
	bash scripts/train_cuda.sh

train-mps:
	bash scripts/train_mps.sh

eval:
	bash scripts/evaluate.sh

sample:
	bash scripts/generate_samples.sh

clean:
	rm -rf outputs/checkpoints/* outputs/logs/* || true
