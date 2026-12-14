
## NSDI '27 Artifact Evaluation

We provide a turnkey Artifact Evaluation suite under [`ae/`](ae/README.md) targeting all three badges (**Artifacts Available**, **Artifacts Functional**, **Results Reproduced**) with container definitions (`docker/Dockerfile`, `docker/apptainer.def`), a <30-minute kick-the-tires check (`bash ae/kick_the_tires.sh`), and 16-GPU `Qwen3-14B` / 8-GPU reproduction scripts (`E1`–`E4`). See [the AE Guide](ae/README.md) and [Reproduction Suite](repro/README.md) for step-by-step instructions.
