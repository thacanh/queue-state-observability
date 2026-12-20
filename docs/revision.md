# Reproduce the revision analyses

The revision adds paired checks for queue-state observations, estimated-wait calibration, reconstructed demand spread, Azure 2021 transfer at original and normalized arrival spacing, achievable feasibility bounds, and three guard interventions. All replay runs use frozen checkpoints. The original artifact remains available under the v1.0.0 tag.

## Analyze archived results without replay

Use Python 3.12 with the Level 1 requirements. From the repository root, choose a new output directory.

    python -m pip install -r requirements-level1.txt
    python scripts/reproduce_revision.py analyze --output regenerated-revision-tables

The command verifies the locked replay identities, shard hashes, row counts, and recorded output checksums, then writes the paired tables to the output directory. The historical evidence is stored in results/revision. The experimental phase labels identify the original records.

| Phase | Comparison |
| --- | --- |
| J1 | Training-fitted wait correction on the two Azure 2019 banks |
| J2 | Guard observation at fixed training and policy inputs, with routing diagnostics for d13 |
| J3 | Wider within-function demand spread at matched offered load |
| J4 | Azure 2021 at normalized load and original arrival spacing |
| J5 | Two feasible scheduling rules with access to realized demand |
| cap | Guard override veto for large functions in Azure 2021 |
| cdf | Guard CDF compressed with the waiting-time estimator held fixed |
| uncertainty-probe | Pilot with shared draws for risk at mean wait and mean risk |
| uncertainty | Full guard wait integration and matched mean-wait comparison |

## Replay the frozen configurations

Install the Level 2 requirements. Obtain revision-replay-inputs.zip and stage the file in a new output directory. See configs/revision/replay_inputs.json for the archive and member SHA-256 digests.

    python -m pip install -r requirements-level2.txt
    python scripts/reproduce_revision.py prepare-replay --asset downloads/revision-replay-inputs.zip --output regenerated-revision-replay

Set QUEUE_REVISION_WORKSPACE to the absolute path printed by the staging command. Run a selected phase with the following entry points.

    python src/revision/run_replays.py J1
    python src/revision/run_guard_followup.py uncertainty --inventory

For the full uncertainty comparison, use the guard replay entry point without the inventory flag.

    python src/revision/run_guard_followup.py uncertainty

The inventory flag reads and verifies the workload and checkpoint identities and prints the plan without executing any full replay. Rerunning the same phase in the same workspace resumes from its committed per-workload shards. Use separate output directories for archive-only analysis and fresh replay. The archived J4 outcomes used as references in the size-cap comparison remain fixed across fresh runs.

For J3, obtain the five unmodified Azure 2019 duration-percentile CSVs from Microsoft and place them at the corresponding paths in configs/revision/provider_inputs.json, relative to the replay output directory. The staged archive already provides the derived Azure 2021 elapsed windows. The original Azure files are distributed by [Microsoft](https://github.com/Azure/AzurePublicDataset) under the [upstream data terms](../data/README.md).

Pool and deadline definitions, validation banks, correction factor, guard settings, and checkpoint identities are in the archived protocol files. Bootstrap intervals are descriptive conditional summaries of the observed banks. Offline schedules with access to realized demands supply achievable upper bounds on the minimum miss rate under the modeled constraints. They are diagnostic comparators.
