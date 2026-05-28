# Game of Life Autoresearch MLX Design

Date: 2026-05-28

## Goal

Build a project that stays close to `autoresearch-mlx`, but replaces text-token language modeling with autoregressive binary prediction over generated Conway's Game of Life trajectories.

The project should preserve the original autoresearch shape:

- `prepare.py` is fixed infrastructure for data generation, loading, and evaluation.
- `train.py` is the mutable experiment file that the research agent edits.
- `program.md` defines the autonomous experiment loop.
- `results.tsv` records experiment outcomes.
- One primary validation metric decides whether an experiment is kept or reverted.

## Chosen Approach

Use a binary language-modeling task over flattened Game of Life trajectories.

Each trajectory is a stream:

```text
flatten(G0), flatten(G1), flatten(G2), ...
```

where each `Gt` is a `32x32` Game of Life board flattened in row-major order. The stream contains only `0` and `1` cell states. There are no separator tokens in the initial benchmark. The fixed board size lets the model infer cell position and timestep phase from sequence offset.

The model is trained autoregressively: given all previous bits in a sampled window, predict the next bit.

## Non-Goals

- Do not build a general Game of Life simulator UI.
- Do not introduce text tokenization, BPE, or downloaded text datasets.
- Do not optimize for large distributed training.
- Do not make the first benchmark depend on variable board sizes.
- Do not make the keep/revert decision depend on many competing metrics.

## Repository Shape

### `prepare.py`

Responsibilities:

- Generate deterministic Game of Life datasets from configured seeds.
- Implement the Game of Life transition rule.
- Save generated trajectories under a local cache directory.
- Provide `make_dataloader(...)` for train, validation, and hard validation splits.
- Provide `evaluate_bpc(...)` as the primary evaluator.
- Provide `--small` data generation for sanity checks.

This file should be treated as fixed by the autoresearch loop.

### `train.py`

Responsibilities:

- Define the MLX model architecture.
- Define the optimizer and training loop.
- Consume dataloaders from `prepare.py`.
- Run for the fixed wall-clock budget.
- Print and append metrics in the expected format.

This is the only file the autoresearch agent should edit during experiments.

The initial baseline should be a small GPT-like causal decoder with a single-logit binary head. A later autoresearch experiment may switch to a two-token softmax if it improves `val_bpc`.

### `program.md`

Responsibilities:

- Instruct the agent to modify only `train.py`.
- Require a fixed-budget experiment per attempted change.
- Use `val_bpc` as the primary keep/revert metric.
- Log all attempts to `results.tsv`.
- Preserve working changes only when `val_bpc` improves.

### `results.tsv`

Columns:

```text
commit	val_bpc	hard_val_bpc	val_acc	status	description
```

`val_bpc` is the primary comparison metric. `hard_val_bpc` and `val_acc` are diagnostic.

## Dataset

### Board Format

- Board size: `32x32`.
- Bits per board: `1024`.
- Flattening: row-major.
- Cell values: `0` for dead, `1` for alive.
- Sequence format: direct concatenation of boards with no separators.

### Splits

Use deterministic seed ranges so all experiments compare against the same data.

- Train: `4096` trajectories from seeds `0..4095`.
- Validation: `512` trajectories from seeds `1_000_000..1_000_511`.
- Hard validation: `512` trajectories from seeds `2_000_000..2_000_511`.

Each trajectory contains `64` boards: one random initial board and `63` subsequent Game of Life steps.

The default train and validation start density is Bernoulli `p=0.5`. Hard validation cycles through Bernoulli densities `p=0.15`, `p=0.30`, `p=0.70`, and `p=0.85` across trajectories. These counts are intentionally modest so local Apple Silicon iteration remains fast while validation is stable enough for the first autoresearch loop.

`prepare.py --small` should generate `16` train trajectories, `8` validation trajectories, and `8` hard-validation trajectories with `8` boards per trajectory.

### Dataloader

The dataloader should sample windows of length `seq_len + 1` from generated trajectory streams:

- `inputs = window[:-1]`
- `targets = window[1:]`

Windows should stay inside a single trajectory and must not cross from the final board of one trajectory into the initial board of another. The dataloader should return MLX arrays with stable shapes. It should avoid padding in the initial benchmark.

## Metric

Primary metric: `val_bpc`, bits per cell.

Definition:

```text
val_bpc = mean(binary_cross_entropy_bits(predicted_next_bit, target_next_bit))
```

Equivalently, average binary cross entropy converted from nats to bits. A random calibrated predictor is expected to be near `1.0` bits per cell. Lower is better.

Secondary diagnostics:

- `val_acc`: next-bit accuracy.
- `hard_val_bpc`: same metric as `val_bpc`, but on hard validation.

The autoresearch keep/revert decision should use only `val_bpc` to keep the loop simple and comparable.

## Baseline Training Loop

The baseline should keep the autoresearch constraints:

- Single-device MLX.
- Fixed wall-clock training budget, following the original spirit of roughly 5 minutes plus evaluation overhead.
- Reproducible seeds.
- Clear final metric line.
- Append one row to `results.tsv` after each run.

The first working baseline should favor correctness and iteration speed over sophistication. Autoresearch can later explore architecture size, sequence length, optimizer settings, positional encodings, convolutional hybrids, loss variants, and sampling strategies inside `train.py`.

## Error Handling

- `prepare.py` should fail clearly if cached data is missing and generation was not requested.
- Dataset generation should be deterministic for a given config and seed.
- Dataloader shape mismatches should raise assertions with concrete expected and actual shapes.
- Evaluation should handle empty or invalid datasets as hard failures rather than returning misleading metrics.
- The training script should log enough context to reproduce a run: seed, seq length, batch size, parameter count, train steps, and elapsed time.

## Tests And Sanity Checks

Minimum checks before trusting the benchmark:

- Game of Life block remains stable after one step.
- Game of Life blinker returns after two steps.
- Generated board arrays contain only `0` and `1`.
- Dataloader targets are exactly inputs shifted by one bit.
- Validation seed ranges are disjoint from train seed ranges.
- A deliberately random predictor scores near `1.0` `bpc`.
- A simple oracle-style evaluator for one-step transitions scores better than random on aligned next-board prediction.

These checks can be lightweight scripts or test functions. They should be fast enough to run during local development.

## Open Experiment Space

Autoresearch can safely explore these in `train.py`:

- Transformer depth, width, heads, and MLP ratio.
- Sequence length and batch size under the same time budget.
- Binary head versus two-token softmax.
- Learned absolute, rotary, or timestep/cell-position-aware embeddings.
- Optimizer and learning-rate schedule.
- Small convolutional or local-neighborhood modules before or inside the decoder.
- Curriculum choices that still consume the fixed dataloaders from `prepare.py`.

Autoresearch should not change the validation data, metric definition, or split boundaries unless the benchmark spec is intentionally revised.

## Acceptance Criteria

The design is implemented when:

- The repo contains the `autoresearch-mlx`-style files: `prepare.py`, `train.py`, `program.md`, and `results.tsv`.
- `prepare.py --small` creates a tiny deterministic Game of Life dataset.
- A normal prepare command creates train, validation, and hard-validation data.
- `train.py` runs end to end with MLX on local Apple Silicon.
- The run prints and records `val_bpc`, `hard_val_bpc`, and `val_acc`.
- The dataloader and Game of Life sanity checks pass.
- `program.md` clearly constrains the research agent to edit only `train.py` and keep changes only when `val_bpc` improves.
