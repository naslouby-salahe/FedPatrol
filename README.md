# FedPatrol

FedPatrol trains a malware detector across IoT sites that can only inspect a few flows per time window. Each site spends most of its budget on suspicious flows, using the shared model and a second model trained only on its own data, and the rest on a patrol plan agreed with the other sites. Raw traffic and labels stay at the site.

## Status

The method, attacks, baselines, studies and reporting are implemented and tested on synthetic data. All studies have run on development seeds only, so there are no confirmed results yet. For the current version of the method, only the detection study and one part of the components study have run; the other tables come from the version before it. Their tables are in [`results/`](results), in folders whose names start with `validation_`. Design changes, approaches tried and findings are recorded in [`docs/research_log.yaml`](docs/research_log.yaml).

## License

MIT, see [`LICENSE`](LICENSE).
