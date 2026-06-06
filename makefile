setup:
	python3 -m venv ./agentic_ai
	pip3 install --upgrade pip

install:
	pip3 install -r requirements.txt

test:
	PYTHONPATH=. pytest -vv --cov=agent --cov=mcp_server tests
	@if [ -d notebooks ]; then PYTHONPATH=. pytest --nbval-lax notebooks/*.ipynb; fi

lint:
	pylint --disable=R,C agent mcp_server

all: install lint test