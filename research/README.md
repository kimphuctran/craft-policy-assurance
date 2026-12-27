# Research programs

The complete reproduction instructions are in the package-root `README.md`. Run commands from that root so input and output locations retain the supplied layout.

| Program | Role |
|---|---|
| `prepare_information_views.py` | Verify original archives; build grouped splits; fit 35 feature-view models; freeze prediction arrays and validation-derived weights |
| `solver_joint.py` | Shared reference-moment support calculations |
| `policy_audit.py` | Policy-family lower certificates and feasible replacement policies |
| `run_policy_study.py` | `census`, `recorded`, `simulation` and `collect` stages |
| `verify_policy_audit.py` | Sixteen focused numerical and scientific-distinction checks |
| `report_policy_study.py` | Validate complete grids; aggregate counts; produce tables, figures and report summaries |
| `run_policy_scaling.py` | Separate 12-workload computational panel |
| `build_policy_explorer.py` | Assemble the self-contained HTML from saved outputs and frozen predictions |
| `verify_policy_explorer.cjs` | Optional Node-based selector, rendering and export checks |

`requirements.txt` contains the complete direct dependencies; `environment.json` records the observed environment. `protocol.json` declares the primary evaluation grid and analysis settings. The preparation-only requirements file is retained for its narrower purpose and should not be used to install the full pipeline.

Per-run analysis JSONs are resumable by filename. To change the protocol or recompute from scratch, use a separate copy without cached run JSONs. Do not mix different analyses in the same results directory. Complete outcomes are used only for the separate retrospective diagnostic calculations, while hidden-outcome payload invariance is checked by the numerical verification program.
