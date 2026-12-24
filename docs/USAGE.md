# Usage

How to build the engine, run it against a host, run the equivalence tests and
time it. The commands are the ones the receipts in
[BENCHMARKS.md](BENCHMARKS.md) and [EQUIVALENCE.md](EQUIVALENCE.md) were made
with. Paths are relative to the repository root; `$CKPT` is
`model.safetensors` of the public π0.5 base checkpoint
(`lerobot/pi05_base`, fp32, safetensors), `$REF` a reference dump directory.

## 1. Build

For single-device π0.5 training on Ascend 950PR, see
[Ascend checks](#ascend-checks).

### CUDA training engine

Requirements: CUDA 12.x toolkit, CMake ≥ 3.24, a C++20 compiler, cuBLASLt and
NCCL (both ship with the toolkit / the CUDA packages), Python ≥ 3.10 with
`numpy` for the ctypes binding. The engine has no Python build dependency and
links no framework.

```bash
git clone https://github.com/LiangSu8899/FlashRT-Train.git
cd FlashRT-Train
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80   # 80: A100/A800; 90: H100/H800
cmake --build build -j 2                      # the library and every test / benchmark binary (-j 2 on shared machines)
export FRT_TRAIN_LIB=$PWD/build/libflashrt_train.so
pip install -e .                              # the `flashrt_train` package (ctypes binding only)
```

Build products: `build/libflashrt_train.so` (the C ABI,
[native/api/flashrt_train.h](../native/api/flashrt_train.h)) and the binaries
under `build/tests/`. `-DFRT_TRAIN_BUILD_TESTS=OFF` builds the library alone.

The build is for one target, a card class ([LAYOUT.md](LAYOUT.md), Targets):
`cuda_sm80` for architecture 80, `cuda_sm90` for 90, printed at configuration.
What a class decides is in `native/targets/<target>/target.h` and the models'
bundles (`native/models/<model>/targets/<target>/bundle.h`): the defaults of
the engine's settings, each with the environment variable that overrides it
and whether the bits follow it. A card of a class without a target runs an
existing target's choices with `-DFRT_TRAIN_TARGET=<target>` and its own
`-DCMAKE_CUDA_ARCHITECTURES`.

Beside the settings, the engine reads switches that only print or dump
(`FRT_TRAIN_SYNC_PROFILE`: its own ranges and operations, synchronized;
`FRT_TRAIN_GEMM_ALGO_LOG`: the algorithm picked for every shape;
`FRT_TRAIN_POLICY_GRAPH_LOG`, `FRT_TRAIN_POLICY_ROWS_LOG`: why a sampler's
graph was dropped, the prefix's rows; for the language-model policy
`FRT_TRAIN_LM_UPDATE_REPORT`, `FRT_TRAIN_LM_GRAPH_REPORT`,
`FRT_TRAIN_LM_FORWARD_PHASES`, `FRT_TRAIN_LM_HANDOVER_TIMES`,
`FRT_TRAIN_LM_DELTA_TIMING`, and the dumps and injections of a diagnosis,
`FRT_TRAIN_LM_DUMP_STREAM`, `FRT_TRAIN_LM_DUMP_ADJOINT`,
`FRT_TRAIN_LM_DUMP_GRADS`, `FRT_TRAIN_LM_FORWARD_INJECT`,
`FRT_TRAIN_LM_INJECT_ADJOINT`). None changes what is computed.

### Ascend checks

The experimental `ascend_950pr` target builds the π0.5 supervised training
step on logical device 0. It uses the `openpi_bf16` profile, flow matching,
gradient clipping and foreach AdamW. The native executable and the NumPy
binding use the same [C ABI](../native/api/flashrt_train.h).

Start in a shell with the CANN environment loaded. The build needs CMake
3.24 or newer, a C++20 compiler and the CANN 9.2.2 development tools with
AscendCL, ACLNN and BiSheng for Ascend C SIMT on `dav-3510`.
Pass `-DFRT_TRAIN_CANN_ROOT=<root>` for the installation containing
`include/` and `lib64/` if `ASCEND_HOME_PATH` does not already point there.

```bash
cmake -S native -B build-ascend -DFRT_TRAIN_TARGET=ascend_950pr \
  -DFRT_TRAIN_PI05_CHECKPOINT="$CKPT"
cmake --build build-ascend -j 2
export FRT_TRAIN_LIB="$PWD/build-ascend/libflashrt_train.so"
ctest --test-dir build-ascend -V
```

Keep `libflashrt_train_simt.so` beside `libflashrt_train.so`. The executable
`build-ascend/train_pi05` needs neither Python nor CUDA. With
`-DFRT_TRAIN_BUILD_TESTS=OFF`, CMake still builds the libraries and executable.

**Training and resume.** Set `$RUN` to a fresh writable directory outside
the repository. The following example generates two synthetic batches with
Python 3.10+ and NumPy. To train on prepared data, supply a batch set in
the format described in § 8. The first command after data preparation
saves the run at step one. The second resumes to a total of two steps.

```bash
export PYTHONPATH="$PWD"
mkdir -p "$RUN"
python3 - "$RUN/batches" <<'PY'
import sys
from flashrt_train.batches import write_synthetic
write_synthetic(sys.argv[1], batches=2, batch=1, cameras=3, text_tokens=200, images="u8")
PY
build-ascend/train_pi05 --checkpoint "$CKPT" --batches "$RUN/batches" \
  --device 0 --arena-gib 16 --steps 1 --state "$RUN/state"
build-ascend/train_pi05 --checkpoint "$CKPT" --batches "$RUN/batches" \
  --device 0 --arena-gib 16 --steps 2 --state "$RUN/state" --resume
```

With both arena options left at zero, the trainer reserves at most 16 GiB
for activations and leaves at least 1 GiB free. An explicit arena size
takes priority. With only a nonzero margin, it reserves the free memory
minus that margin. The examples use batch one. Parameters, gradients,
optimizer state and CANN workspaces use additional device memory. A saved
training state occupies about 20 GB on disk. Allow tens of gigabytes of
additional scratch space for the executable comparison, which writes
several states and an exported weights file.

**Python checks.** The [trainer check](../tools/pi05/ascend_train_check.py)
uploads three BF16 camera images per sample through `flashrt_train.device`
and calls `flashrt_train.native.Trainer`. It saves the first step through
`flashrt_train.train_state`, then compares a continuous second step with
one resumed in a new trainer. It checks the loss, gradient norm, clip
coefficient, step count and a SHA-256 digest of each parameter, gradient
and moment. The [executable check](../tools/pi05/train_app_check.py)
compares the executable and binding on the same batches, including the
learning rates, exported weights, a resume and state interchange by CRC.

```bash
python3 tools/pi05/ascend_train_check.py --abi-only
python3 tools/pi05/ascend_train_check.py --checkpoint "$CKPT" --dir "$RUN"
TMPDIR="$RUN" python3 tools/pi05/train_app_check.py --checkpoint "$CKPT" \
  --app build-ascend/train_pi05 --batch 1 --steps 2 --arena-gib 12
```

Add `--save-reference "$RUN/engine"` to the checkpoint invocation of
`ascend_train_check.py` to keep the first batch, mean loss and pre-clip
gradient shards. Add `--reference-only` to stop after that backward.
These are engine outputs. A same-device host comparison requires a separate
host run with the same inputs and the controls in
[EQUIVALENCE.md](EQUIVALENCE.md).

**Scope.** Use one host thread and the trainer's own stream. The runtime
owns AscendCL for the process. The schedule uses packed keys, BF16
attention logits and separate gate and up projections. It takes one
224 × 224 frame from each of one to three cameras. External streams,
cuBLAS algorithm overrides, other precision
profiles, fused optimizers, distributed training, LoRA, freezing by name,
soft prompts, image history, policy rollouts and RL are outside this target.
Leave CUDA-specific `FRT_TRAIN_*` overrides unset. If a device error
interrupts an optimizer update, create a fresh trainer and restore the last
complete checkpoint. A rejected backward invalidates the previous gradient.

**Native checks.** CTest registers 22 tests with the public checkpoint.
Omit the checkpoint option in a fresh build directory for 19 tests.
The checkpoint adds two loader tests and the training check, and extends
both patch tests. CTest runs the linear, matmul, patch, action head and
checkpoint loader checks with `FRT_TRAIN_ASCEND_FP32_MODE` set to 0 and
4 (ACLNN `cubeMathType` for FP32). BF16 always uses 0. Direct runs default
to mode 0. The runtime checks the device name at startup.

- `ascend_abi` checks the C ABI defaults and rejects unsupported
  configurations without loading a model. `ascend_train` runs two steps
  with the public weights and synthetic inputs. A second trainer restores
  the first step in memory and uses separate forward/backward and optimizer
  calls. The test compares the second step's outputs and the bytes of all
  parameters, gradients and moments.
- `test_ascend_buffer` checks pinned staging, copies, stream order and FP32
  addition. `test_ascend_images` checks interleaved RGB bytes mapped to
  planar normalized BF16 images.
- `test_ascend_activation` checks GELU, GeGLU, SiLU, gating and scaling
  in the training schedule. `test_ascend_transformer` covers adaptive
  RMSNorm, rotary embeddings and the repeated-token embedding gradient.
- `test_ascend_linear` checks the two projection shapes against a double
  precision reference, rejects a shifted output and checks BF16 bias rounding.
- `test_ascend_matmul` checks transposed inputs, batched products, row pitch,
  read-only broadcast, dX and dW, gradient accumulation and an FP32 output
  from BF16 inputs. The implementation supports alpha 1 and beta 0 or 1.
  It packs padded inputs on the device and writes only logical output
  columns. Each batch entry is processed separately.
- `test_ascend_action_head` starts from synthetic BF16 hidden states, checks
  the FP32 projection, flow-matching losses and gradients through the cast,
  and verifies the bias-gradient sum. It checks noising independently and
  tests FP32 and BF16 masks with zero, 350 and 650 active entries. The
  last case rounds its denominator to 648 under the BF16 mask contract.
  These checks use exactly representable data for the unmasked case.
  The mask count uses CANN's accumulation order. The head takes two
  default foreach AdamW steps. A fresh optimizer restores
  the first step's in-memory snapshot and repeats the clipped second step.
  Outputs, gradients, parameters and both moments must match bit for bit.
- `test_ascend_optimizer` checks mixed and BF16-only clipping, frozen
  parameters, zero gradients, decay and the dtype rounding of each
  foreach operation against scalar formulas. The SIMT reduction uses
  integer operations on binary64 encodings for exact squares and
  round-to-nearest-even additions in the same order as `optimizer.cu`.
  Only group sums return to `FlatAdamW` for the final norms and coefficient.
  The update runs on the device. Fused and sharded optimizers are rejected
  at construction.
- `test_ascend_rows` checks channel-first patches, FP32 and BF16 position
  tables and ordered gradient sums. Bias and position gradients form FP32
  partials over 32 successive rows and sum them in order. Accumulation
  adds the previous gradient before the final dtype store.
- `test_ascend_patch` exercises three synthetic cameras with exact products.
  It checks the FP32 patch projection, bias and position sum, the BF16
  cast and gradients from a supplied tower gradient. With the checkpoint
  it also runs one synthetic image through the public patch embedding and
  first LayerNorm. It checks the projection against a double precision
  bound, then the cast and norm bitwise from the actual FP32 sum.
- `test_ascend_layer_norm` checks the ordered FP32 statistics and BF16
  forward and backward operations, including accumulation and the extra
  BF16 rounding before a residual addition. It also checks RMSNorm with
  FP32 weights and weight gradients.
- `test_reduction_order` runs the original kernel suite for statistics,
  column sums, LayerNorm, RMSNorm and softmax in both directions. The
  combined norm calls compute the statistics and outputs in one launch.
- `test_ascend_softmax` checks the BF16 forward and backward against a
  host evaluation using device exponentials. It includes empty mask rows,
  pitched storage and in-place gradients. A separate check compares the
  exponentials with a double precision reference.
- `test_ascend_vision_attention` runs split attention on synthetic Q, K
  and V for 16 heads of width 72 and 256 tokens. Equal scores within
  a row give exact probabilities while keeping nonzero query and key
  gradients. This check omits the learned projections.
- `test_weights_load` loads the public checkpoint in the `openpi_bf16`
  profile, checks the tied embedding and four parameter round trips, and
  compares the FP32 projection with bias and the BF16 projection without
  bias against the same error bounds used on CUDA.

## 2. Hosts

The engine is tested against two public hosts of the same model, both from
[openpi](https://github.com/Physical-Intelligence/openpi): its PyTorch port
(`PI0Pytorch`) and its original JAX implementation. The host supplies the
reference: a *dump* of one training step (inputs, intermediate boundaries,
every parameter gradient, the parameters after one optimizer step, a second
forward) that the tests read. A third host, LeRobot's π0.5, is timed in each
of its training forms (§ 2.3); a reference dump from it is not written yet.

### 2.1 openpi PyTorch

An environment with openpi's PyTorch dependencies (`torch`, `transformers
4.53.2` with openpi's `transformers_replace` copied in, as openpi's README
describes) and openpi's `src/` on `PYTHONPATH`.

```bash
# the reference dump: forward, backward, clip, one AdamW step, a second forward (about 25 GB at batch 1)
python tools/hosts/openpi/dump_reference_openpi.py --checkpoint $CKPT --out $REF --batch 1 --seed 1234
# the host's own noise: the same step with the one-code perturbation (tools/sigma_assess.py reads these as the control)
python tools/hosts/openpi/dump_reference_openpi.py --checkpoint $CKPT --out ${REF}_hp1 --batch 1 --seed 1234 --perturb-seed 12345
# the host's second run of the same samples (the batch doubled): the yardstick of the scalar readings
python tools/hosts/openpi/dump_reference_openpi.py --checkpoint $CKPT --out ${REF}_dup --batch 1 --seed 1234 --duplicate-batch
```

The dump runs the host in its reference arithmetic (TF32 off after
construction, so the fp32 layers are exact); the host's production form for
timing is the one `scripts/train_pytorch.py` runs (TF32 on, gradient
checkpointing as configured, foreach AdamW).

### 2.2 openpi JAX

An environment with openpi's JAX dependencies (`jax[cuda12] 0.5.3`, `flax`,
`optax`, `augmax`) and openpi's `src/` on `PYTHONPATH`. The JAX model is built
from the same safetensors checkpoint: [tools/hosts/openpi/openpi_jax.py](../tools/hosts/openpi/openpi_jax.py)
inverts openpi's JAX→PyTorch conversion, so the two hosts start from identical
fp32 weights.

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python tools/hosts/openpi/bench_host_openpi_jax.py --checkpoint $CKPT --batch 1 4 8   # step time (section 4)
```

(The fp32 train state is 43.5 GB and the jitted step donates it; XLA's
default 75% preallocation is not enough for batch 8 on an 80 GB device. The
first step at each batch size compiles, 70–100 s.)

The JAX reference dump writes the same layout as the PyTorch one, so the same
tests read it:

```bash
# the PyTorch dump's inputs, so both hosts and the engine see one batch (about 70 GB: fp32 gradients and masters)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python tools/hosts/openpi/dump_reference_openpi_jax.py --checkpoint $CKPT --out $REF_JAX \
    --inputs $REF/inputs.safetensors
# the host's second run of the same samples (the batch doubled): the host pair the tests read scalars against
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python tools/hosts/openpi/dump_reference_openpi_jax.py --checkpoint $CKPT --out ${REF_JAX}_dup \
    --inputs $REF/inputs.safetensors --duplicate-batch
```

The dump re-expresses the forward with the model's own modules, checks the
loss against openpi's `compute_loss` (equal up to XLA's fusion choices; the
gap is recorded in `meta.json`), runs the f32 matmuls at `highest` precision
(the reference arithmetic; the host trains under XLA's default, TF32 on
Ampere, and at that setting its step is not bit-reproducible between
processes), and writes gradients and updated parameters under the PyTorch
host's names and in its dtypes (the JAX host holds fp32 parameters and casts
to bf16 at use; `master_step1` carries the fp32 values).
Its form against the engine's profiles is read in [BENCHMARKS.md](BENCHMARKS.md)
§ 4 and [EQUIVALENCE.md](EQUIVALENCE.md); the engine's frontend for JAX arrays
is the next item on the [roadmap](ROADMAP.md).

### 2.3 LeRobot

A checkout of [LeRobot](https://github.com/huggingface/lerobot) with its
`src/` on `PYTHONPATH` (its π0.5 policy needs transformers ≥ 5.4 and Python
≥ 3.12; `peft` for the LoRA form) and the PaliGemma tokenizer in the local
Hugging Face cache (`HF_HUB_OFFLINE=1` keeps it from reaching the hub). The
checkpoint is the LeRobot directory of `lerobot/pi05_base` (`config.json` +
`model.safetensors`); the tool loads it through `PI05Policy.from_pretrained`
and then places the tensors a current transformers names differently (the
SigLIP tower's prefix), reporting what is left so that no timing runs on
random weights:

```bash
export PYTHONPATH=<lerobot>/src HF_HUB_OFFLINE=1
python tools/hosts/lerobot/bench_host_lerobot.py --checkpoint <lerobot pi05_base dir> --batch 1 4 8 --steps 6 --warmup 2                 # --policy.dtype=bfloat16
python tools/hosts/lerobot/bench_host_lerobot.py --checkpoint <dir> --batch 1 4 8 --gradient-checkpointing                                 # + gradient checkpointing
python tools/hosts/lerobot/bench_host_lerobot.py --checkpoint <dir> --batch 1 4 --dtype float32 [--amp]                                   # the config default (TF32), use_amp
python tools/hosts/lerobot/bench_host_lerobot.py --checkpoint <dir> --batch 1 4 8 --lora | --train-expert-only | --freeze-vision-encoder   # partial-parameter forms
python tools/hosts/lerobot/bench_host_lerobot.py --checkpoint <dir> --batch 1 4 8 --compile                                                # compile_model, max-autotune
```

One step is `policy.forward` (the mean flow-matching loss), backward,
`clip_grad_norm_` at the policy's clip norm and the policy's AdamW preset, as
`lerobot_train.py` runs it on one device; the batch is the policy's own
preprocessor over synthetic observations of the checkpoint's features. The
results are in [BENCHMARKS.md](BENCHMARKS.md) § 5.

### 2.4 Partial-parameter forms: frozen parameters and LoRA

The hosts train subsets of the model: LeRobot's `freeze_vision_encoder`
(`requires_grad=False` on the SigLIP tower), `train_expert_only` (on all of
PaliGemma), and PEFT LoRA (low-rank pairs over the action expert's q/v
projections and the action and time projections, every base parameter
frozen). The engine takes the same forms:

- `frozen`: name fragments; a parameter whose name contains one is frozen.
  LeRobot's two sets are `vision_tower` and `paligemma.`. A frozen parameter
  gets no gradient and no optimizer state, and the backward leaves out every
  part only frozen parameters would need: a frozen tower is not walked (the
  projector's weight gradient is still formed); a frozen PaliGemma leaves out
  the VLM half of every joint layer, and the attention backward runs over the
  action tokens' query rows alone.
- `adapter`: a PEFT adapter directory (`adapter_config.json` +
  `adapter_model.safetensors`, as `PeftModel.save_pretrained` writes it). Its
  pairs load as fp32 parameters `<linear>.lora_A.weight` / `<linear>.lora_B.weight`
  next to the linear's weight, every base parameter is frozen (as PEFT does),
  and each adapted linear runs as PEFT's: `y = base(x) + B(A(x_f32)) * alpha/r`
  in fp32, rounded to the base output's dtype. Dropout, rsLoRA, DoRA and
  `modules_to_save` are refused.

Both are `Trainer` arguments / `frt_trainer_config` fields; the tests and
benchmarks read `FRT_TRAIN_FROZEN` (comma-separated) and `FRT_TRAIN_ADAPTER`.
The gradients of the trainable parameters are the full step's: a frozen form
is checked against the engine's own full step bit for bit
(`test_partial_forms`), and every form against the host's dump of the same
form (the dump tool's `--freeze <fragments>` and `--lora [--lora-r 8 --lora-alpha 8]`,
which saves the initial adapter under `<out>/adapter`):

```bash
# the host in LeRobot's three forms (openpi's PyTorch model with the same requires_grad sets / PEFT targets)
python tools/hosts/openpi/dump_reference_openpi.py --checkpoint $CKPT --out $REF_FV --freeze vision_tower
python tools/hosts/openpi/dump_reference_openpi.py --checkpoint $CKPT --out $REF_EO --freeze paligemma.
python tools/hosts/openpi/dump_reference_openpi.py --checkpoint $CKPT --out $REF_LORA --lora          # PEFT in the host's environment
# the engine in each form, the same tests
FRT_TRAIN_FROZEN=paligemma. build/tests/test_partial_forms $CKPT 1                        # trainable grads vs the full step
FRT_TRAIN_FROZEN=paligemma. build/tests/test_backward_reference $CKPT $REF_EO ${REF_EO}_dup
FRT_TRAIN_ADAPTER=$REF_LORA/adapter build/tests/test_step_reference $CKPT $REF_LORA ${REF_LORA}_dup
FRT_TRAIN_ADAPTER=$REF_LORA/adapter build/tests/bench_step $CKPT 8 6 2 --activation-budget-gib auto
```

## 3. Equivalence tests

The engine's form is selected by environment variables read by every test
binary: the objective, the precision profile, the optimizer implementation,
the text length, clipping (the openpi host's form below; a production host's
form is documented with its reference).

```bash
export FRT_TRAIN_OBJECTIVE=flow_matching FRT_TRAIN_PROFILE=openpi_bf16 FRT_TRAIN_ADAMW=foreach \
       FRT_TRAIN_TEXT_TOKENS=200 FRT_TRAIN_MAX_GRAD_NORM=1
build/tests/test_weights_load       $CKPT                 # m0: every parameter found, dtype per profile, nothing left over
build/tests/test_forward_reference  $CKPT $REF            # m1: masks and positions exact; every boundary against the one-code drift
build/tests/test_backward_reference $CKPT $REF ${REF}_dup # m2: every parameter gradient next to the engine's own yardsticks
build/tests/test_step_reference     $CKPT $REF ${REF}_dup # m3: step-1 update, total norm, step-2 loss; optimizer exact checks
build/tests/test_c_abi              $CKPT                 # the library's step bit for bit the engine's
build/tests/step_digest             $CKPT 1 2             # the Tier-1 anchor: digests of grads / params / moments after two steps
```

The JAX host's form is the `openpi_jax` profile with fp32 masters and fp32
attention scores; against `$REF_JAX` (section 2.2):

```bash
export FRT_TRAIN_PROFILE=openpi_jax FRT_TRAIN_ADAMW=fused_fp32_master FRT_TRAIN_ATTENTION_LOGITS=fp32
build/tests/test_forward_reference  $CKPT $REF_JAX
build/tests/test_backward_reference $CKPT $REF_JAX ${REF_JAX}_dup
build/tests/test_step_reference     $CKPT $REF_JAX ${REF_JAX}_dup
```

`test_kernels_forward`, `test_kernels_backward`, `test_attention`,
`test_reduction_order`, `test_activation_policy`, `test_dynamic_text`,
`test_adamw_torch` are the kernel- and policy-level tests (no dump needed;
`test_adamw_torch` reads `tools/hosts/torch/dump_adamw_reference.py`'s output). The
sources are `tests/native/pi05/test_m{0,1,2,3}_*.cpp` (the kernel-level ones in `tests/native/kernels/`); the binaries carry the names
above. What each line of output means, and how a `[beyond]` reading is
judged against the host's own draws, is in [EQUIVALENCE.md](EQUIVALENCE.md);
`tools/sigma_assess.py` does that judgement from the tests' CSVs
(`FRT_TRAIN_GATE_CSV=<path>`).

## 4. Timing

Speed is reported only from same-window, interleaved runs: host, engine, host,
engine on the same GPU within minutes of each other, medians over the timed
steps, both of the host's forms where it has two. The scripts:

```bash
# engine: one step = forward, backward, clip, AdamW; synthetic inputs of the host's shapes
build/tests/bench_step $CKPT 8 6 2 --activation-budget-gib auto            # batch 8, 6 timed steps after 2 warm-up
FRT_TRAIN_SYNC_PROFILE=1 build/tests/bench_step $CKPT 8 4 2 --activation-budget-gib auto   # per-range breakdown
# openpi PyTorch host, production form (TF32 on, checkpointing on, foreach AdamW) and without checkpointing
python tools/hosts/openpi/bench_host_openpi.py --checkpoint $CKPT --batch 1 4 8 --steps 6 --warmup 2
python tools/hosts/openpi/bench_host_openpi.py --checkpoint $CKPT --batch 1 4 8 --steps 6 --warmup 2 --no-gradient-checkpointing
python tools/hosts/openpi/profile_host_openpi.py --checkpoint $CKPT --batch 1 4 8          # the host's time by sub-structure
# openpi JAX host
python tools/hosts/openpi/bench_host_openpi_jax.py --checkpoint $CKPT --batch 1 4 8
# LeRobot host, each of its forms (section 2.3)
PYTHONPATH=<lerobot>/src HF_HUB_OFFLINE=1 python tools/hosts/lerobot/bench_host_lerobot.py --checkpoint <lerobot pi05_base dir> --batch 1 4 8 --steps 6 --warmup 2
```

`--activation-budget-gib auto` is the engine's default policy (keep as many
layer activations as the arena has room for; recompute the rest; the
gradients are the same bits either way). The results and the exact machine
state they were taken in are in [BENCHMARKS.md](BENCHMARKS.md).

## 5. The data path

The speed numbers of § 4 feed the step synthetic inputs; a real run feeds it
from a LeRobot dataset (openpi's PyTorch trainer and LeRobot's both do), where
every sample decodes one video frame per camera on the CPU inside a DataLoader
worker. `flashrt_train.data` is the path that keeps up with the step:

- `build_frame_cache` / `tools/data/build_frame_cache.py`: decode every camera of
  the dataset once, sequentially (the cheap order), into one flat
  `uint8 [total_frames, H, W, 3]` file per camera, optionally resized to the
  model's input size on the way. 224×224 frames are 150 KB each. Frames are
  written and read with positional I/O, never memory-mapped. Put the cache on
  a local disk: random 150 KB reads from a network share run two orders of
  magnitude slower than from a local NVMe, and mmap writeback on a FUSE share
  stalls outright.
- `CachedLeRobotDataset`: the items `LeRobotDataset` returns (frames, action
  windows with their `_is_pad` masks, the scalar columns, the task string),
  frames read from the cache instead of decoded. `tools/data/check_frame_cache.py`
  compares it with `LeRobotDataset` on random items bit for bit.
- `GpuImageAugment`: crop, rotation and color jitter on the device on the
  uint8 batch, output the engine's bf16 images in [-1, 1].
- `DevicePrefetcher`: the next batch uploaded on a side stream while the step
  runs.

```bash
export PYTHONPATH=$PWD:<lerobot>/src
python tools/hosts/lerobot/make_lerobot_synthetic.py --root $DATA/synth --episodes 30 --frames 200 --cameras 3   # a dataset without anyone's recordings
python tools/hosts/lerobot/bench_dataloader_lerobot.py --root $DATA/synth --repo-id synthetic/pi05_cams --batch 8 --workers 0 4 16 --engine-step-ms 624
python tools/data/build_frame_cache.py --root $DATA/synth --repo-id synthetic/pi05_cams --cache $DATA/synth_cache --workers 16 [--size 224 224]
python tools/data/check_frame_cache.py --root $DATA/synth --repo-id synthetic/pi05_cams --cache $DATA/synth_cache
FRT_TRAIN_LIB=build/libflashrt_train.so python tools/data/bench_data_path.py --root $DATA/synth --repo-id synthetic/pi05_cams \
    --cache $DATA/synth_cache --batch 8 --workers 0 4 8 --checkpoint $CKPT        # loader rates, and the step fed by the cache vs alone
taskset -c 0-7 env FRT_TRAIN_LIB=build/libflashrt_train.so python tools/data/bench_data_path.py --root $DATA/synth --repo-id synthetic/pi05_cams \
    --cache $DATA/synth_cache --batch 8 --skip-loader --host-feed --checkpoint $CKPT --engine-workers 6 [--adapter <peft dir>]
    # at a core budget: the step alone, fed the hosts' way (LeRobotDataset + CPU transforms), fed from the cache
```

The results are in [BENCHMARKS.md](BENCHMARKS.md) § 6.

## 6. Rollouts and on-policy updates

The policy schedule and its gates ([POLICY.md](POLICY.md)):

```bash
# does a row depend on its GEMM's row count? (cuBLASLt, every linear and attention shape of the step)
build/tests/probe_row_invariance 32
# a sample's forward alone vs in batches of other sizes and orders; --heuristic shows the per-shape algorithms
build/tests/test_width_invariance $CKPT [--heuristic]
# schedule / width / replay gates, the kept-prefix update's gradients (frozen prefix forms), rollout time by width
build/tests/test_policy_rollout $CKPT --widths 1 8 32 64
FRT_TRAIN_FROZEN=paligemma. build/tests/test_policy_rollout $CKPT --widths 8 32 64
# the gates with the language model's MLP run two samples at a time (a chunk of a batch reads as its own samples)
FRT_TRAIN_MLP_CHUNK_SAMPLES=2 build/tests/test_policy_rollout $CKPT --widths 4
# timing at another reference: 0 pins one fixed row count for every operator, N the algorithms of N samples
build/tests/test_policy_rollout $CKPT --time-only --reference-width 0 --widths 1 8 32 64
FRT_TRAIN_SYNC_PROFILE=1 build/tests/test_policy_rollout $CKPT --time-only --widths 32      # where a rollout's time goes

# the sampler as a device graph: replayed rollouts against eager ones bit for bit, and the time by width
PYTHONPATH=$PWD FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_sampler_graph.py --checkpoint $CKPT --widths 1 2 8 32
# a rollout's fused evaluation against the call-by-call one bit for bit, and the time of each by width
PYTHONPATH=$PWD FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_fused_check.py --checkpoint $CKPT --widths 1 2 8 32
# the attention's two products at a rollout's, a prefix's and a training batch's shapes, by the reference they are pinned at
build/tests/bench_policy_attention 30 256 8 2048 8                         # reps, then (reference rows, reference batch) pairs
# gradient accumulation: backwards summed as the host's `.grad +=`, bit for bit, under each AdamW form
PYTHONPATH=$PWD FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_accumulation.py --checkpoint $CKPT --adamw fused_fp32_master
# the host's own rollout against its own recomputation (and, with --engine, the engine next to it)
PYTHONPATH=$PWD:$OPENPI/src FRT_TRAIN_LIB=build/libflashrt_train.so python tools/hosts/openpi/rollout_mismatch_openpi.py \
    --checkpoint $CKPT --width 8 --engine
# the loop: rollout, replay, update, rollout; engine and (--host) openpi's model, prefix kept and recomputed
PYTHONPATH=$PWD:$OPENPI/src FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_loop.py \
    --checkpoint $CKPT --width 32 --minibatch 32 --host
```

From a host:

```python
from flashrt_train.native import Trainer

policy = Trainer("pi05.safetensors", objective="policy", gemm_algo="invariant", frozen=["paligemma."], device=0)
policy.set_policy_graph(True)                                          # optional: the sampler's steps as one device graph, the same bits
# rollout: the prefix once, then the sampler (sigma / step_noise: the flow-SDE transition; None: the ODE sampler)
policy.policy_prefix(images, lang_tokens, lang_masks)                  # bf16 images, as for a step
policy.policy_sample(noise, actions, steps=10, sigma=sigma, step_noise=eps, trace_x=xs, trace_v=vs)
policy.policy_export(records)                                          # uint8 [W, policy.policy_record_bytes()]: the replay buffer's share
# update: the records of a minibatch's transitions, any size and order (idx: device int64 rows of the store)
policy.policy_import(records, rows=idx)
policy.policy_forward_kept(x, t, v)                                    # v == the rollout's velocity of these transitions, bit for bit
loss = host_loss(v_leaf := v.clone().requires_grad_(), ...); loss.backward()
policy.policy_backward(v_leaf.grad.contiguous()); policy.optimizer_step(lr)
# the next policy_prefix / policy_sample runs on the updated weights: nothing is copied or reloaded
```

`policy_forward(images, lang_tokens, lang_masks, x, t, v)` is the update's
forward from the observation itself (the whole forward again): the way for
forms that train prefix parameters, whose kept keys and values would be stale.

`gemm_reference_width` (8 unless given) is the width, in samples, at which
`"invariant"` picks its algorithms: rollouts and updates at that width cost
what the per-shape heuristic costs, other widths pay for running its choice
([POLICY.md](POLICY.md) § 5). The rollout and the trainer must use the same
value; inside one `Trainer` they do.

[FlashRT](https://github.com/flashrt-project/FlashRT) serves this schedule
behind its Pi0.5 frontend surface (`Pi05TorchFrontendIsomorphic`, branch
`feat/pi05-sm80-train-isomorphism`): prompts and frames in, actions and the
trace out, the trainer attached.

The on-policy loop over this schedule ([RL.md](RL.md)), on LIBERO:

```bash
# PPO over the flow policy's denoising chain; an evaluation before the first update and every --eval-every iterations
PYTHONPATH=$PWD FRT_TRAIN_LIB=build/libflashrt_train.so python examples/ppo_libero.py \
    --checkpoint-dir <dir> --libero <LIBERO> --sim-python <sim venv>/bin/python --libero-config <dir> \
    --suite libero_10 --tasks 0,7 --iterations 100 --json run.jsonl
#   --devices 0,1                 the loop as a data-parallel group, a process per device
#   --workers N                   simulators, a multiple of --envs: that many rounds at once, the same episodes
#   --egl-device N[,N...]         where the simulators render: one device for every rank, or one per rank
#   --keep-scene                  resets after an environment's first keep the scene; its check runs first and refuses a task that fails
#   --checkpoint FILE --resume FILE   the run's state between iterations; a resumed run is the run that did not stop
#   --eval-episodes N             every evaluation over each task's first N initial states
#   --gemm-algo heuristic         the control arm: GEMM algorithms picked per call shape, as a framework does
#   --phases                      the rollout and the update timed phase by phase
# advantage-conditioned improvement (RECAP's algorithm 1), stage by stage; RL.md lists the stages
python tools/data/libero_demonstrations.py --dataset <LeRobot LIBERO dataset> --libero <LIBERO> --suite libero_10 --out <demos>
BASE=<pi05 base model.safetensors> CKPT_DIR=<pi05 LIBERO checkpoint dir> DEMOS=<demos> LIBERO=<LIBERO> SIM_PYTHON=<sim venv>/bin/python \
LIBERO_CONFIG=<dir> OPENPI=<openpi>/src FRT_TRAIN_LIB=build/libflashrt_train.so \
V_PRE_STEPS=... PI_PRE_STEPS=... PI_0_STEPS=... V_K_STEPS=... PI_K_STEPS=... examples/recap_algorithm1.sh <output directory>
PYTHONPATH=. python -m pytest tests/rl tests/test_train_state.py           # formulas and the state's round trip, CPU
# a run stopped and resumed against the run that did not stop, on one device and in a group
PYTHONPATH=$PWD FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/resume_check.py --checkpoint $CKPT --dir <scratch directory> --devices 0,1
```

## 7. Driving the engine from a host

[flashrt_train/native.py](../flashrt_train/native.py) wraps the C ABI for
anything that gives a device pointer (PyTorch tensors, CUDA array interface
objects); masks and times are host arrays. The trainer owns the parameters,
the gradients and the optimizer state; the host owns everything else.

A robot with fewer than three cameras passes `image_masks` (host `[batch, 3]`,
0 where a camera is absent) to `step`, `forward_backward`, `policy_prefix`
and `policy_forward`, as the host's observation carries its image masks: the
absent camera's tokens are padding, attended by nothing and left out of the
positions. Any image stands in for it. The reference gates run on a dump made
with `tools/hosts/openpi/dump_reference_openpi.py --absent-cameras 2`.

```python
import os
os.environ["FRT_TRAIN_LIB"] = "/path/to/libflashrt_train.so"
from flashrt_train.native import Trainer

trainer = Trainer("pi05.safetensors", device=0, profile="openpi_bf16", objective="flow_matching",
                  adamw="foreach", text_tokens=200, max_grad_norm=1.0)
for step, batch in enumerate(loader):
    lr = schedule(step)                                   # the host's schedule, the host's value
    r = trainer.step(images, lang_tokens, lang_masks, actions, noise, lr=lr, time=times)
    print(r.loss_mean, r.grad_total_norm)                 # the clip statistics come back with the loss
for p in trainer.params():                                # names and shapes as in the checkpoint
    trainer.read_param(p.index, host_tensor_for(p))       # weights out, e.g. to save in the host's format
trainer.close()
```

What a step takes beyond the base inputs (`loss_mask`, `soft_prompt_tokens` +
`dataset_id`, `image_frames`), the three accumulation-order choices
(`gemm_algo`, `mlp_gate_up`, `key_pitch`, `attention_logits`) and
data-parallel training (`comm_unique_id`, `set_comm`, `shard_optimizer`) are
described in the README's engine section; each is a `Trainer` argument or the
`FRT_TRAIN_*` variable of the same name. The C ABI itself is
[native/api/flashrt_train.h](../native/api/flashrt_train.h): one `frt_trainer_config`
struct, `frt_trainer_step`, per-parameter read/write, and `frt_abi_version()`
(hosts should check it; the field set grows with the version).

## 8. Training without Python

`apps/train_pi05` is the step with what a run needs around it and nothing
else: no framework, no interpreter. It is built with the library (`train_pi05`
beside `libflashrt_train.so`), includes only the C ABI's header and links only
the shared library. It owns no data pipeline: it trains from a set of
pre-processed batches that a host writes once, the way the host prepares them
for its own trainer.

```bash
# a batch set: flashrt_train/batches.py (BatchWriter), or any writer of the layout native/runtime/batches.h states
python -c "from flashrt_train import batches; batches.write_synthetic('$DATA/set', batches=64, batch=8)"

build/train_pi05 --checkpoint $CKPT --batches $DATA/set --steps 30000 \
    --profile openpi_bf16 --adamw foreach --lr 2.5e-5 --warmup-steps 1000 --decay-steps 30000 --decay-lr 2.5e-6 \
    --state $RUN/state --state-every 1000 --weights-out $RUN/model.safetensors --log $RUN/log.jsonl
build/train_pi05 ... --state $RUN/state --resume          # goes on from the saved step
```

- **Schedule.** Linear warmup into a cosine decay, in one of two hosts'
  forms: `--schedule factor` (a LambdaLR factor times the peak, the default)
  or `--schedule openpi` (openpi's PyTorch launcher's own, whose cosine runs
  over the steps after the warmup).
- **Batches.** A directory of flat files, the batches back to back: the
  images as `uint8` pixels (the engine maps them) or as the bf16 images the
  step takes (a host that augments on its side), the tokens and their masks,
  the actions, the noise and the times of the objective. The set is read in
  order, one batch ahead of the step, and wraps at its end.
- **State.** `--state` is the layout `flashrt_train.train_state` writes: a run
  saved by the executable resumes in the Python binding and the reverse.
  `SIGINT` and `SIGTERM` finish the step, save and exit with code 3.
- **Weights.** `--weights-out` is a safetensors file of every parameter under
  its checkpoint name, in the dtype the trainer holds it in.
- **Log.** One JSON line per step: the batch, the loss in full precision, the
  gradient norm, the clip coefficient, the learning rate, the step's time.

`tools/pi05/train_app_check.py` holds the executable to the binding on the same
batches: every step's loss, gradient norm and learning rate, the parameters
after the last step, the weights file, a run stopped and resumed, and the
executable's state restored by the binding are the same bytes, next to a
control that must differ.

```bash
PYTHONPATH=. FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/train_app_check.py --checkpoint $CKPT [--images bf16] [--adamw fused_fp32_master]
```

## 9. Every check in one command

`tools/sandbox/gates.py` runs what needs no simulator and no dataset, in four
tiers, each only where what it needs is at hand: the packages' formula tests
and the documents' paths against the tree (CPU); the kernel-level tests (a device and a build); the π0.5 gates (a
checkpoint: the step's digest, the C ABI, width invariance, the policy
schedule, the update's arithmetic, iterations of the on-policy loop on the
synthetic environment with the records in either place, the framework-free
executable against the binding); the language-model pipeline's tests on its
small models. It is what to run first on a new card and after a change.

```bash
python tools/sandbox/make_lm_models.py $WORK/lm          # the language model's small models, from nothing (the host's packages)
PYTHONPATH=. python tools/sandbox/gates.py --build build --checkpoint $CKPT --lm-models $WORK/lm \
    [--anchor "<grads> <params> <exp_avg> <exp_avg_sq>"] [--reference-lib other/libflashrt_train.so] [--only kernels,pi05]
```

The last line is a receipt, `sandbox gates: passed=<n> failed=<n> skipped=<n>`,
and the exit code the number of failures. `--anchor` holds the training step's
digest to a known one (a Tier 1 change keeps it); `--reference-lib` holds the
language model's update to another build's bits under seven configurations.

