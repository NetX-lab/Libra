
## NSDI '27 Artifact Evaluation

We provide a turnkey Artifact Evaluation suite under [`ae/`](ae/README.md) targeting the **Artifacts Available** and **Artifacts Functional** badges, featuring container definitions (`docker/Dockerfile`, `docker/apptainer.def`), a ~3-minute kick-the-tires smoke check (`bash ae/kick_the_tires.sh`), and a **~38-minute (`< 1 hour`) single-node `8× H200` live functional verification suite** (`bash ae/run_all.sh`) exercising `E1`–`E4`. See [the AE Guide](ae/README.md) and [Reproduction Suite](repro/README.md) for step-by-step instructions.
