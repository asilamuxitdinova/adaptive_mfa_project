# Context-Aware MFA. `make run` starts the whole website on this computer.
PORT  ?= 8001
PY    := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
MODEL := models/keystroke_typenet.json
RUN   ?= run4_keycodes
WEB_SRC := $(shell find web/src web/index.html web/vite.config.js web/package.json -type f)
GO_SRC  := $(wildcard server/*.go server/go.mod)
PY_TESTS := $(patsubst tests/%.py,py-%,$(wildcard tests/test_*.py))
.DEFAULT_GOAL := help
.PHONY: help run dev build test test-go test-py setup setup-keystroke check-gpu data-keystroke train-keystroke use-keystroke check-model

help: ## Show this list
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  make %-17s %s\n", $$1, $$2}'

run: build check-model ## Build and start the website at http://localhost:8001 (PORT=... to change)
	@echo "Open http://localhost:$(PORT)   (stop with Ctrl+C)"
	./server/mfaweb -addr 127.0.0.1:$(PORT) -model $(MODEL) -results results -static web/dist

dev: server/mfaweb web/node_modules check-model ## Start with live reloading of the Vue code
	@./server/mfaweb -addr 127.0.0.1:8001 -model $(MODEL) -results results & pid=$$!; \
	trap "kill $$pid 2>/dev/null" EXIT INT TERM; cd web && npm run dev

build: web/dist/index.html server/mfaweb ## Build the Vue app and the Go server

web/node_modules: web/package.json web/package-lock.json
	cd web && npm ci --no-audit --no-fund
	@touch $@

web/dist/index.html: web/node_modules $(WEB_SRC)
	cd web && npm run build

server/mfaweb: $(GO_SRC)
	cd server && go build -o mfaweb .

check-model:
	@test -f $(MODEL) || { echo "Missing $(MODEL). Copy it from the computer that has it, or run: make use-keystroke"; exit 1; }

test: ## Run all tests (Python and Go, side by side)
	@$(MAKE) --no-print-directory -j4 test-go $(PY_TESTS)

test-go:
	cd server && go vet ./... && go test ./...

test-py: $(PY_TESTS)
py-%: tests/%.py
	@$(PY) -m pytest -q $<

setup: ## Create the Python environment for training (needs internet)
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install --no-deps facenet-pytorch==2.6.0

setup-keystroke: ## Smaller environment with only what training the typing model needs
	python3 -m venv .venv
	.venv/bin/pip install "numpy>=1.26" pyarrow "huggingface_hub>=0.25" "torch>=2.5" "matplotlib>=3.8" "pytest>=8.0"

check-gpu: ## Check that PyTorch can use the GPU
	@$(PY) -c "import torch,sys; ok=torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'not usable by PyTorch (check nvidia-smi)'); sys.exit(not ok)"

data-keystroke: ## Download the typing dataset (about 0.8 GB)
	$(PY) scripts/prepare_data.py --only keystroke

train-keystroke: check-gpu ## Train and evaluate the typing model as a new run (GPU); the live model is untouched
	mkdir -p results/$(RUN)
	@nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv -l 5 > results/$(RUN)/keystroke_gpu_log.csv & log=$$!; \
	trap "kill $$log 2>/dev/null" EXIT INT TERM; \
	$(PY) scripts/train_keystroke.py --all-participants --epochs 200 --patience 15 \
	  --out models/keystroke_typenet_$(RUN).pt --log results/$(RUN)/keystroke_training_log.csv
	-$(PY) scripts/summarize_gpu_log.py results/$(RUN)/keystroke_gpu_log.csv --training-log results/$(RUN)/keystroke_training_log.csv --out results/$(RUN)/keystroke_gpu_summary.md
	$(PY) scripts/evaluate_keystroke.py --model models/keystroke_typenet_$(RUN).pt --results results/$(RUN)
	$(PY) scripts/evaluate_keystroke_enrolment.py --model models/keystroke_typenet_$(RUN).pt --results results/$(RUN)
	@echo; cat results/$(RUN)/keystroke_results.md results/$(RUN)/keystroke_enrolment.md

use-keystroke: ## Switch the website to the model of RUN (after train-keystroke)
	cp models/keystroke_typenet_$(RUN).pt models/keystroke_typenet.pt
	cp results/$(RUN)/keystroke_* results/
	$(PY) scripts/fit_trust.py
	$(PY) scripts/evaluate_selector.py
	$(PY) scripts/export_go_model.py
	$(PY) scripts/build_website.py
