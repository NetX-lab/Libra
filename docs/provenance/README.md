# Project Rename & Compliance Provenance (`Libra` → `Monza`)

This directory preserves verifiable cryptographic, platform, and bibliographic
evidence proving that **Monza** (`https://github.com/NetX-lab/Monza`, Python
distribution `monza-agentic-rl`) is the official in-place rename and direct
continuation of **Libra** (`https://github.com/NetX-lab/Libra`, Python
distribution `libra-agentic-rl`).

---

## 1. Summary of Continuity

| Attribute | Pre-Rename (`Libra`) | Post-Rename (`Monza`) | Continuity Proof |
| :--- | :--- | :--- | :--- |
| **System / Project Name** | `Libra` | `Monza` | Same authors, organization (`NetX-lab`), and MIT license |
| **GitHub Repository URL** | `https://github.com/NetX-lab/Libra` | `https://github.com/NetX-lab/Monza` | In-place GitHub rename on `2026-12-14` (HTTP 301 permanent redirect) |
| **GitHub Repository ID** | `1317118119` | `1317118119` | Immutable GitHub numeric `databaseId` |
| **GitHub GraphQL Node ID** | `R_kgDOToGgpw` | `R_kgDOToGgpw` | Immutable GitHub GraphQL node identifier |
| **Repository Created At** | `2026-07-30T10:00:29Z` | `2026-07-30T10:00:29Z` | Recorded in [`github_repo_identity_20261214.json`](github_repo_identity_20261214.json) |
| **Python Package Name** | `libra-agentic-rl` (`0.2.0`) | `monza-agentic-rl` (`0.2.0`) | `RL_Framework` module layout preserved |
| **Root Git Commit SHA-1** | `4d2a9350d6b6332815afce2f54c7c3d17c97d17a` | `4d2a9350d6b6332815afce2f54c7c3d17c97d17a` | Identical Git DAG root (`2026-07-31 10:59:26 +0800`) |
| **Pre-Rename `main` Commit** | `62138181baf47bf181c3bb785c98fa55d1762d4e` | Ancestor commit + tag `legacy/libra-pre-rename` | Recorded in [`libra_git_lineage_manifest.txt`](libra_git_lineage_manifest.txt) |
| **Paper / Preprint Title** | *Libra: Efficient Resource Management for Agentic RL Post-Training* (`arXiv:2606.03077`) | *Monza: Causality-Guided Scheduling and Resource Coordination for Agentic RL Post-Training* (USENIX NSDI '27) | Identical author list and system architecture |

---

## 2. Key Technical Identifier Mapping (`Libra` → `Monza`)

For compliance audits, reproduction scripts, and historical log cross-referencing,
the following identifiers were systematically renamed on `2026-12-14`:

- **Environment Variables**: `LIBRA_HYBRID_*` → `MONZA_HYBRID_*`,
  `LIBRA_KV_STORAGE_PATH` → `MONZA_KV_STORAGE_PATH`,
  `LIBRA_CAPTURE_BEHAVIOR` → `MONZA_CAPTURE_BEHAVIOR`,
  `LIBRA_CHECK_PREFIX_CACHE` → `MONZA_CHECK_PREFIX_CACHE`,
  `LIBRA_CSRC_CACHE_DIR` → `MONZA_CSRC_CACHE_DIR`,
  `LIBRA_DEEPSEEK_V4_CUDA_GATE_PASSED` → `MONZA_DEEPSEEK_V4_CUDA_GATE_PASSED`.
- **HTTP Routes & Serving Headers**: `/libra/kv/*` → `/monza/kv/*`,
  `x-libra-request-id` → `x-monza-request-id`,
  `x-libra-optimizer-revision` → `x-monza-optimizer-revision`,
  `x-libra-capture-behavior` → `x-monza-capture-behavior`,
  `x-libra-service-generation*` → `x-monza-service-generation*`.
- **Classes, Schemas & Files**:
  - `LibraCPUOffloadConnector` → `MonzaCPUOffloadConnector`
  - `libra-ehp-lanes-v1` → `monza-ehp-lanes-v1`
  - `libra.phase_trace.v1` → `monza.phase_trace.v1`
  - `docs/assets/libra-overview.png` → `docs/assets/monza-overview.png`
  - `infra/elastic/csrc/libra_ibverbs.c` (`libra_ibv_*`) → `infra/elastic/csrc/monza_ibverbs.c` (`monza_ibv_*`)
  - `LIBRA_RING_*` / `LIBRA_CTRL_*` / `libra_2sm_ring_allreduce_kernel` → `MONZA_RING_*` / `MONZA_CTRL_*` / `monza_2sm_ring_allreduce_kernel`
  - `scripts/analyze_libra_experiment.py` → `scripts/analyze_monza_experiment.py`

---

## 3. Independent Third-Party Verification Procedure

Any compliance reviewer, open-source legal auditor, or artifact evaluator can
independently verify the continuity between `Libra` and `Monza` in three steps:

### Step A — Verify GitHub Repository Identity & Permanent Redirect
Querying the former `NetX-lab/Libra` endpoint and the current `NetX-lab/Monza`
endpoint via the GitHub REST API resolves to the **exact same immutable numeric
repository ID (`1317118119`) and GraphQL node ID (`R_kgDOToGgpw`)**:

```bash
gh api repos/NetX-lab/Libra --jq '{id: .id, node_id: .node_id, full_name: .full_name, created_at: .created_at}'
gh api repos/NetX-lab/Monza --jq '{id: .id, node_id: .node_id, full_name: .full_name, created_at: .created_at}'
```

### Step B — Verify Historical `Libra` Files Directly from Git Object Storage
Inspect the immutable pre-rename `Libra` commit (`62138181baf47bf181c3bb785c98fa55d1762d4e`,
tagged `legacy/libra-pre-rename`) directly inside this repository's Git history:

```bash
git show 62138181baf47bf181c3bb785c98fa55d1762d4e:pyproject.toml
git show 62138181baf47bf181c3bb785c98fa55d1762d4e:README.md | head -n 45
git show 62138181baf47bf181c3bb785c98fa55d1762d4e:LICENSE
```

### Step C — Verify Root Commit Ancestry
Confirm that `HEAD` descends directly from the original `2026-07-31` `Libra`
public release root commit `4d2a9350d6b6332815afce2f54c7c3d17c97d17a`:

```bash
git merge-base --is-ancestor 4d2a9350d6b6332815afce2f54c7c3d17c97d17a HEAD && echo "VERIFIED_ANCESTOR"
```

---

## 4. Bundled Evidence Files

- [`NOTICE`](../../NOTICE) — Root-level legal & open-source compliance notice.
- [`github_repo_identity_20261214.json`](github_repo_identity_20261214.json) — Captured GitHub API responses for both `repos/NetX-lab/Libra` (redirect resolution) and `repos/NetX-lab/Monza`, confirming identical `id: 1317118119` and `node_id: "R_kgDOToGgpw"`.
- [`libra_git_lineage_manifest.txt`](libra_git_lineage_manifest.txt) — Cryptographic Git commit/tree/blob hashes and commit log snapshot prior to the `Monza` rename.
