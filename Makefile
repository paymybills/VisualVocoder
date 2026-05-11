.PHONY: install model run clean

PYTHON_BIN ?= python3.11
VENV_PYTHON = .venv/bin/python3
PIP = .venv/bin/pip
MODEL_URL = https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task
MODEL_PATH = assets/hand_landmarker.task

# Create virtualenv and install dependencies
install:
	@command -v $(PYTHON_BIN) >/dev/null || (echo "Python 3.11 is required. Install it or override with PYTHON_BIN=python3.10"; exit 1)
	$(PYTHON_BIN) -m venv .venv
	$(PIP) install -r requirements.txt
	$(MAKE) model

model:
	@mkdir -p assets
	@if [ ! -f $(MODEL_PATH) ]; then \
		if command -v curl >/dev/null; then \
			curl -L -o $(MODEL_PATH) $(MODEL_URL); \
		elif command -v wget >/dev/null; then \
			wget -O $(MODEL_PATH) $(MODEL_URL); \
		else \
			echo "Missing curl or wget; please install one to download the model"; \
			exit 1; \
		fi; \
	fi

# Step 1: Run the gesture engine
run:
	cd python && ../$(VENV_PYTHON) main.py

# Future: build C++ audio engine
cpp-build:
	cd cpp && mkdir -p build && cd build && cmake .. && make -j$$(nproc)

# Future: run full system (Python + C++)
full: cpp-build
	cd python && ../$(VENV_PYTHON) main.py &
	cd cpp/build && ./handwave_audio

clean:
	rm -rf cpp/build
	find . -name "__pycache__" -type d -exec rm -rf {} +
