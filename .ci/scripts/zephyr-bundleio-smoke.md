# Corstone-320 BundleIO smoke test

`test_zephyr.sh` runs these blocks from the selected west workspace. Each
workspace gets its own firmware build directory.

<!-- RUN setup_corstone320 -->
```sh
ET="${ET:-$(realpath "$(west list executorch -f '{abspath}')")}"
source "$ET/examples/arm/arm-scratch/setup_path.sh"
```

<!-- RUN test_ethos-u85_smoke -->
```sh
WORKSPACE_ID="$(pwd -P | sha256sum | cut -c1-12)"
SMOKE_DIR="$ET/out/zephyr/smoke/corstone320/$WORKSPACE_ID"
SMOKE_MODEL="$ET/extension/module/test/resources/bundled_program.bpte"
CAPTURE="$SMOKE_DIR/capture-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$SMOKE_DIR"
ARMFVP_EXTRA_FLAGS="-C mps4_board.subsystem.ethosu.num_macs=256 --simlimit 10" west build -p always -d "$SMOKE_DIR/embedded" -b mps4/corstone320/fvp "$ET/zephyr/samples/bundleio" -t run -- -DET_PTE_FILE_PATH="$SMOKE_MODEL" | tee "$SMOKE_DIR/embedded.log"
grep -q 'BundleIO verification PASS' "$SMOKE_DIR/embedded.log"
grep -q 'Model run PASS' "$SMOKE_DIR/embedded.log"
python "$ET/zephyr/samples/bundleio/run.py" --board mps4/corstone320/fvp --target ethos-u85-256 --build-root "$SMOKE_DIR/builds" --model "$SMOKE_MODEL" --etdump --output "$CAPTURE"
test -s "$CAPTURE/run.etdump"
python -m pytest -q "$ET/zephyr/samples/bundleio/tests"
```
