# Documentation index

| Doc | Contents |
|---|---|
| [01_requirements.md](01_requirements.md) | Track B requirements → implementation → validation mapping |
| [02_research.md](02_research.md) | Tavus models/APIs; open-source candidates (MuseTalk, Wav2Lip, LatentSync, Ditto, NeRF/3DGS, LiveTalking); model selection |
| [03_architecture.md](03_architecture.md) | System and streaming data flow, directory layout, dependencies |
| [04_plan.md](04_plan.md) | Experiment plan, fine-tuning strategy, metrics, schedule, risks |
| [05_E0_data_inspection.md](05_E0_data_inspection.md) | Recordings, preprocessing, data protocol (splits) |
| [06_experiments.md](06_experiments.md) | **Experiment report**: objective, hypothesis, config, result, decision for each experiment |
| [07_results_summary.md](07_results_summary.md) | **Auto-generated tables** of every run, paired comparisons, training runs |
| figures/ | results chart, training curves, before/after frames |

Machine-readable records:
- `experiments/registry.yaml`: definition, status and decision of every experiment
- `experiments/log.csv` and `experiments/runs/<id>.json`: measured metrics and full configs
- `data/manifest.json`: hash-pinned dataset version (D2)
- `ckpt/<run>/{config,history,summary}.json` (local; the LoRA weights are published separately)

Status as of 2026-11-26:
- **done:** E0, E0.5, GT, E1, E3b, E2a, E2c, E4a (train), E4.before, E4a.po0 (AFTER), E4a.po2 (rejected), E3c (streaming; selected chunk 100 / lookahead 120)
- **next:** E2e (idle texture switch) → final 30 s clip → E5 robustness → E6 final → README / write-up / demo
