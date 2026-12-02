# Versions in this repository

Plain source snapshots (no git history) of the versions that were tested together.

| component | commit |
|---|---|
| `tempest/` (Tempest 1.14.0-dev) | `24680c070` "Merge branch 'feature/symbolic-smg-sound' into 'main'" |
| `tempestpy/` | `73dd7b0` "Merge branch 'feature/dd-wrapper-valuation-query' into 'main'", plus the pin bump in `pyproject.toml` (`STORM_GIT_COMMIT` = the Tempest commit above) |
| `minigridsafe/` | `8c1b4da5` "refactor(prism)!: derive the model type from adversary_mode" |

The Dockerfile builds Tempest from `tempest/`, then tempestpy against that build (`STORM_STRICT=OFF`, because the snapshot has no git history to check the pinned commit against), then installs `minigridsafe/`.

## Test notes (from the development machine, Tempest Debug build)
- Sparse engine: shields for adversary modes `strategy` (MDP) and `adversarial` (SMG), including bounded properties, build and block all violations of a random agent in the test mazes (12x12 and 20x20, one adversary).
- DD engine (`engine="dd"`): MDP shields only. Symbolic SMG shields raise `NotImplementedError`. The valuation passed to a DD shield must contain exactly the model variables (extra keys such as `stepsAdvBlue` from `make_obs_to_values(include_plan_state=True)` raise a `KeyError`).
- Actions of the adversary are ignored in the `ActionLookup`: `ActionLookup.from_dict({...}, ignore=["AdvBlue_Step"])` (strategy) or the `AdvBlue_Move_*` labels (adversarial).
- The Docker image itself has not been built or tested by the author of this file.
