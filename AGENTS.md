# Agent instructions — QM9 Molecular GNN

## Session continuity

- At the start of every session, read this file, `PROJECT_CONTEXT.md` and `PROGRESS.md` in the repository root. Read the README for the public-facing scope.
- Inspect the actual repository, relevant code, Git branch and working tree (`git status --short --branch`). Treat source code, tests and recorded results as evidence of implementation; flag discrepancies with documentation.
- Summarize the current phase, blockers and next task before substantial work. Do not treat planned work as completed.
- If synchronization is needed, ask the user before pulling. Prefer `git pull --ff-only` on a clean working tree; stop on conflicts or divergence. Never discard local changes.
- Update `PROJECT_CONTEXT.md` when durable scientific or technical decisions change. Update `PROGRESS.md` after meaningful work and before handoff, including incomplete work and the exact next action.
- Keep these files concise, avoid duplicating implementation details and link to code, configs and result files instead of copying them.

## Collaboration and learning

- This is both a learning project and a small scientific ML study, not a leaderboard exercise.
- Work incrementally. Explain the goal and proposed approach before substantial changes. Do not implement future phases prematurely.
- Explain important tensor shapes, graph operations, data transformations and model components. Connect code to the relevant scientific concepts without unnecessary chemistry derivations.
- Critically assess user proposals using explicit criteria. Identify weaknesses, confounders and simpler alternatives. Do not agree automatically or claim improvement without evidence.
- Distinguish established facts, accepted decisions, hypotheses, open decisions and experimentally supported findings.
- For a significant feature, architecture or methodology change, state the limitation addressed, scientific/mathematical motivation, implementation, expected effect, comparison protocol and limitations. Seek user approval before implementing significant research decisions.
- Make small routine implementation decisions autonomously within the agreed task; disclose material assumptions. Ask before changing scope, dataset splits, target selection, core architecture or evaluation protocol.
- Write repository documentation, notebooks, code comments and identifiers in English. Use clear, concise explanations.

## Implementation standards

- Use Python, PyTorch and PyTorch Geometric. Verify installed versions and QM9 field semantics against the relevant official implementation.
- Preserve the existing `requirements.txt` and per-machine virtual environments. Do not introduce `pyproject.toml`, a new dependency manager or global installations unless agreed. Propose dependency changes and document platform-specific PyTorch installation if necessary.
- Use portable paths and the active project environment. Never hardcode local usernames, credentials or hardware paths.
- Write readable modular code, descriptive identifiers, type hints where useful and docstrings for nontrivial functions. Avoid unnecessary abstractions and empty scaffolding.
- Keep exploratory notebooks readable, with short theory sections, executable examples, figures and interpretations. Move reused logic into modules as needed.
- Prefer native PyTorch/PyG operations where appropriate. Validate shapes, dtypes, devices, indexing, edge alignment and graph batching.
- Preserve raw dataset objects where possible; use explicit, composable transformations without accidental repeated feature concatenation or mutation across experiments.
- Keep visualizations scientific: units, readable axes, consistent labels and meaningful captions.

## Scientific methodology

- Start with simple baselines before adding complexity. Compare GCN and GAT with the same input information before introducing bond features into GAT.
- Standard GCNConv accepts scalar edge weights, not general multidimensional edge attributes. Verify how edge features actually enter attention or messages in each layer.
- Treat feature additions and architecture changes as separate experimental factors. Use controlled ablations and comparable tuning budgets; report parameter counts where useful.
- Fix and record dataset split indices, random seeds, configurations, software versions and preprocessing. Use the same splits for paired comparisons.
- Fit normalization and any learned preprocessing on training data only. Use validation data for selection and reserve test data for the final evaluation protocol. Never feed true targets into predictors.
- Report MAE in original target units; supplement with RMSE and other justified metrics. Report variability across seeds for final comparisons. Do not combine raw errors in incompatible units.
- Distinguish topology-only inputs from optimized 3D geometry inputs. Do not claim that a geometry-based model predicts from topology alone.
- Preserve permutation invariance for graph-level scalar predictions. Geometric scalar predictions should also be invariant to rigid rotations and translations; use invariant features or appropriate architectures.
- Test the actual contribution of handcrafted features; deterministic transformations of existing features are not independent information.
- Do not interpret attention coefficients as faithful explanations without further validation.
- Record negative results and rejected approaches with reasons. Never fabricate metrics, completed tests, citations or scientific findings.

## Testing and verification

- Test important feature transformations on simple molecules and real QM9 samples. Check bidirectional bond consistency and expected feature dimensions.
- When using spatial edges, check edge deduplication, bond/nonbonded labels, aligned attributes and isolation of distinct batched molecules.
- When geometry features are implemented, test invariance under rigid transforms. For model tests, include appropriate numerical tolerances.
- Run relevant tests or small smoke runs after changes; state exactly what ran and what could not be verified.
- Keep experiments reproducible through scripts/configs once notebook prototypes mature. Save machine-readable results with run identifiers and configuration references.

## Git and repository hygiene

- Do not overwrite or revert existing user work. Inspect diffs before changing existing files.
- Do not commit, push, pull, switch branches, rewrite history or perform destructive Git operations without user approval. Never force-push or run destructive reset/clean commands without explicit approval.
- Review `.gitignore`: exclude local virtual environments, downloaded datasets, caches, secrets, temporary files and large checkpoints by default. Keep selected reproducible result summaries and figures where appropriate.
- Do not publish the repository, choose a license or change remote settings without approval.
- Keep README public-facing and accurate. Do not include private conversation details or unverified claims.

## End-of-task handoff

- Summarize changes, decisions, checks performed, limitations and the next step.
- Update progress with concrete files/results and unresolved issues. Update context only for durable changes.
- Check the working tree and propose a commit if appropriate; the user controls commit/push approval.
