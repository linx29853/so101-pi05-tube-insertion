PYTHON ?= python3
CONFIG ?= configs/pi05_so101.json
export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)
CLI = "$(PYTHON)" -m soarm101_pi05.cli
COMMANDS = check plan status review preview export verify run

.PHONY: help setup test $(COMMANDS)
help:
	@echo 'make setup | test | <command> [CONFIG=...] [PYTHON=...] [ARGS="..."]'
	@$(CLI) --help
setup:
	"$(PYTHON)" -m pip install -e .
test:
	"$(PYTHON)" -m unittest discover -s tests -v
$(COMMANDS):
	@$(CLI) $@ --config "$(CONFIG)" $(ARGS)
