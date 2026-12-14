.PHONY: test smoke profile

test:
	python -m pytest -q tests

smoke:
	bash scripts/smoke_test.sh

profile:
	python tools/profile_model.py --config configs/deenet_r50_eb4_352.json --size 352 --device auto
