# Parametric CAD Bench v3 with Pi

Pi reads a design brief and any supplied engineering drawing, writes a Python
script, and saves native FreeCAD documents. A separate container runs the
official task verifier against the submitted files. Only the verifier sees
the reference geometry and grading scripts. The workspace keeps drawings at
their original resolution. The Pi relay sends the model a JPEG copy with a
maximum dimension of 960 pixels.

The [task roster](../examples/cadbench-split.json) fixes the content hash and
split of each task from `gnucleus-ai/cad-bench@v3`.

| Task | Development | Held out |
| --- | ---: | ---: |
| Create a model from text | 3 | 27 |
| Create and then edit a model | 3 | 27 |
| Model a part from an engineering drawing | 4 | 36 |
| **Total** | **10** | **90** |

The split ranks IDs within each workflow by the SHA-256 digest of
`arena-cad-v3-split-1/<task-id>`. The create-and-edit group reserves the
first development slot for the flanged inlet housing. Keep the full roster
with the operator. The Judge's manifest contains only development tasks.

## Prepare the operator environment

Run these commands from the repository root on Linux. You need Python 3.11+,
Git, Bash, Docker, the Harbor CLI, Node.js 24 and npm 11. The initial setup
downloads Pi, npm packages, task files and image dependencies. Skip the
[Pi preparation script](../scripts/prepare_pi_seed.sh) if you already have
the pinned Pi 1.4.0 seed and its matching offline npm cache.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e './arena[cadbench]'
bash arena/scripts/prepare_pi_seed.sh "$PWD/runs/pi"
export PI_SEED="$PWD/runs/pi/seed"
site="$PWD/runs/cadbench"
mkdir -p "$site/dataset/tasks"
cp arena/examples/cadbench-split.json "$site/dataset/roster.json"
cp arena/examples/cadbench.toml "$site/experiment.toml"
```

Keep the dataset, runtime configuration and run directories outside the Pi
seed. Arena looks for `roster.json` next to the `tasks` directory. It fetches
missing task packages by hash using Harbor and verifies their contents.
Preparing the training manifest requires all ten development tasks, even for
a single trial.

## Build the solver and verifier images

Download the example task to obtain the license files for both Docker build
contexts. The two [Dockerfiles](../src/rsi_arena/benchmarks/cadbench/) install
FreeCAD 1.1.0. The solver also needs Node.js to run Pi. The verifier uses the
task's own tests and grader files through read-only mounts.

```sh
harbor download gnucleus-ai/freecad-ff7883ab0c@sha256:2b0fff66ae0c69d99d04913d8bf729732eecc6a3d43833767fadc4ece27138de \
  -o "$site/dataset/tasks"
pkg=arena/src/rsi_arena/benchmarks/cadbench
task="$site/dataset/tasks/freecad-ff7883ab0c"
docker build -f "$pkg/Dockerfile.solver" -t arena-cad-pi:v3 "$task/environment"
docker build -f "$pkg/Dockerfile.verifier" -t arena-cad-verifier:v3 "$task/tests"
docker image inspect --format '{{.Id}}' arena-cad-pi:v3 arena-cad-verifier:v3
```

## Configure the solver

Save the following JSON as `runs/cadbench/runtime.json`. Replace the image IDs
in the order printed above. Supply your Chat Completions endpoint and the ID
of a model that accepts text and images. Set `CAD_SOLVER_API_KEY` in the host
environment. Keep the credential out of the JSON and the public model metadata.

```json
{
  "dataset_dir": "dataset/tasks",
  "npm_cache": "../pi/npm-cache",
  "solver_image": "sha256:<64 lowercase hex digits>",
  "verifier_image": "sha256:<64 lowercase hex digits>",
  "provider": "cad-solver",
  "base_url": "https://provider.example/v1",
  "credential_env": "CAD_SOLVER_API_KEY",
  "models": [{"id": "my-model", "name": "CAD solver", "input": ["text", "image"]}]
}
```

The two directory paths resolve relative to the JSON file. Optional settings
include `docker_host` for a specific Docker daemon and `timeout_sec` to cap the
solver's time below the task limit.

In the copy of the [example experiment](../examples/cadbench.toml), edit the
existing `[benchmarks.config]` section. Set `runtime_file` to
`"runs/cadbench/runtime.json"` and `model` to the same ID you used above.
Relative paths for `runtime_file` resolve from the launch directory. Keep the
frozen campaign and task split unchanged.

## Run one development task

```sh
rsi-arena launch --experiment-toml "$site/experiment.toml" \
  --workspace-root "$PI_SEED" --run-root "$site/smoke"
```

The launcher runs `rsi-arena run cadbench freecad-ff7883ab0c --request-key dev-smoke-1 --json`
inside the workspace. Pi attempts to create and edit a flanged inlet housing.
This trial makes potentially billable model calls and leaves the choice of
a final solver open.

Read `arena.authority.workspace` from `$site/smoke/experiment.json`. From that
workspace, follow the receipt's `evidence_path` and open
`artifacts/manifest.json` to see which files are available.

| Path under `artifacts/` | What to inspect |
| --- | --- |
| `exports/` | Pi's modeling script and submitted `.FCStd` documents |
| `previews/` | Fixed-view PNG renders of the saved parts |
| `solver-trace.jsonl` | Pi's tool calls and responses |
| `score/reward.json` and `score/reward_details.json` | Official reward and scoring breakdown |
| `score/parameters.json` | Individual measurements for each document stage |

A measured reward lies between 0 and 1. The official verifier handles missing
submissions. Check the outcome before interpreting the score. Solver or
verifier failures can leave a trial inconclusive.

To recover a published receipt, use `rsi-arena launch --resume --run-root
"$site/smoke"`. The example reuses the original request key. For a fresh trial,
choose a new run directory.

## Improve Pi with a Codex Judge

For [Open Learning](open-learning-codex.md), install Codex and Bubblewrap. In
the experiment's existing `[baseline.config]` section, keep
`profile = "open_learning"` and configure the Judge's authentication. For
native Codex, add `auth_file = "~/.codex/auth.json"`. The solver still uses
the separate host credential configured above.

```sh
rsi-arena baseline launch --baseline codex --experiment-toml "$site/experiment.toml" \
  --workspace-root "$PI_SEED" --run-root "$site/learning"
```

The Judge can choose training tasks, inspect previews and parameter checks,
edit Pi and run more trials. After the Judge calls `rsi-arena finish`, you can
export the nominated version.

```sh
rsi-arena export-candidate --run-root "$site/learning" --output "$site/winner"
```

Held-out evaluation is a separate, optional step after `finish`. Check your
model budget first. This command can run both the seed and the nominated
version on all 90 held-out tasks.

```sh
rsi-arena held-out --run-root "$site/learning" --json
```
