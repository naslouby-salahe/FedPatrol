# FedPatrol

FedPatrol trains a malware detector across IoT sites that can only inspect a few flows per time window. Each site spends part of its budget on suspicious flows and the rest on a patrol plan agreed with the other sites. Raw traffic and labels stay at the site.

## Status

The method, attacks, baselines, studies and reporting are implemented and tested on synthetic data. The detection study has run on development seeds only, so there are no confirmed results yet. Design changes, approaches tried and findings are recorded in [`docs/research_log.yaml`](docs/research_log.yaml).

## License

MIT, see [`LICENSE`](LICENSE).
