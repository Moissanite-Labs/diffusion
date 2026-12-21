.PHONY: test clean

test:
	bash tests/run_all.sh

clean:
	$(MAKE) -C cpp20/stage1_dssc clean
