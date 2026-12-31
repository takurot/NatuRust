# Realism data contract

The [dataset registry](../validation/datasets/) records authorized local trajectories for FEM and human evaluation. The checked-in [manifest](../validation/datasets/manifest.json) has no independent trajectories. The [R1 baseline](../validation/realism_baseline.json) contains the separate historical FEM archive. Synthetic fixtures exercise numerical behavior.

## Historical archive

The registry uses the 52 R1 comparisons and their existing drive and displacement hashes. The historical split maps fitted to train, development to validation, and unseen to test. The quality filter yields 10 train, 11 validation, and 25 test comparisons. Six doubtful comparisons, two fitted and four unseen, remain available for inspection with their original exclusion reasons. The archived cases share one source shape, so the archive's unseen cases measure held-out motions and support conditions within that shape. Independent validation across shapes or participants requires separate registered trajectories.

| Motion | Historical FEM references with quality `ok` (none / bra / sports / bikini) | Independent FEM | Independent human |
| --- | ---: | --- | --- |
| Walk | 0 / 0 / 0 / 0 | unavailable | unavailable |
| Run | 3 / 4 / 0 / 3 | unavailable | unavailable |
| Deceleration or stop | 0 / 0 / 0 / 0 | unavailable | unavailable |
| Turn | 0 / 0 / 0 / 0 | unavailable | unavailable |
| Dance | 9 / 9 / 9 / 9 | unavailable | unavailable |
| Jump or landing | 0 / 0 / 0 / 0 | unavailable | unavailable |
| Arm raise or posture change | 0 / 0 / 0 / 0 | unavailable | unavailable |

Four running sports references are doubtful. The accepted sports dance references cover the archived dance conditions. Running needs separate quality evidence. See [R1 archive conventions](REALISM_SPEC.md#archive-and-split) and the [notice for the gait-motion-lab-derived drive](../THIRD_PARTY_NOTICES.md).

## Register a local trajectory

1. Place a UTF-8 numerical CSV under the intended manifest directory. Supply `time_s` and `POINT_axis_m` for every point in this order: `T1,T2,U1,U2,U3,U4,U5,M1,M2,M3,M4,M5,N1,N2,N3,N4,N5,B2,B3`. Use `x,y,z` within each point. Record displacement from rest in metres, with the local thorax axes pointing body left, up, and forward. Time is in seconds and strictly increasing. Include at least three finite samples. Registration treats CRLF and LF as the same CSV content.
2. Write a case metadata JSON using the [manifest schema](../validation/datasets/schema.json). The metadata is one entry without its `sha256`. Record motion, support condition, side, volume in mL, and sampling conditions. Map every canonical point to its source marker or mesh correspondence ID. Record provenance with a source locator or citation, the data license, and an explicit reuse permission reference.
3. For FEM, document geometry, materials, solver, integration step, mesh resolution, and convergence, resolution, contact, and element orientation checks. A case marked `ok` requires all four checks to pass. Mark questionable cases `doubtful` and describe the cause.
4. For human observations, register only anonymized, consented numeric measurements of adults. Use opaque participant, shape, and sequence IDs. Record the study ethics approval and participant consent references, and confirm the permitted use under the data license. Keep ethics records, identifiers, and images in their authorized storage. The registry stores reference strings and numeric trajectories.
5. Reuse the same shape ID, participant ID, and sequence ID for repeated observations or derived exports of the same source. Give every full sequence a single split. The checker rejects overlapping shape, participant, or sequence IDs across train, validation, and test. It also rejects duplicate case IDs and duplicate trajectory content. Land a fixed manifest revision and its data hashes before evaluating a model against the independent test split.

Use a private registry directory for trajectories whose licenses restrict redistribution. The commands below keep the trajectory in place, register the case with its SHA-256 checksum, and validate it against the other registered entries.

The checker compares parsed numeric samples to detect duplicate trajectories across decimal formats, CSV quoting, and signed zeros. When a manifest is named through a symlink, CSV paths are relative to the target manifest's directory.

```sh
python -m validation.datasets --registry /path/to/authorized/manifest.json register /path/to/case.json
python -m validation.datasets --registry /path/to/authorized/manifest.json check
python -m validation.datasets --registry /path/to/authorized/manifest.json report
```

`report` includes the historical archive and separate independent FEM and human coverage matrices by motion and support. Each modality lists eligible test IDs and exclusion reasons. The report includes a canonical manifest SHA-256 and the per-case CSV hashes. Retain them with evaluation results. The checker enforces the declared IDs, metadata and trajectory structure. The dataset owner verifies the licence, cohort independence, and measurement quality against the original records.

For offline experiments with the bundled archive, `validation.datasets.archived_split_cases(split)` returns quality-eligible R1 cases for `train`, `validation`, or `test`. Keep the unseen archive cases out of parameter selection. Report independent FEM and human metrics separately when either type becomes available.

## Availability review

| Source examined | Use for this project |
| --- | --- |
| Scurr, White and Hedger walking and running experiment | The study reports trunk-relative trajectories from nipple and trunk markers. No reusable 19-point trajectory package or permissions for this project's use were established in the linked public record. The published results can guide motion and coordinate choices. [Study record](https://pubmed.ncbi.nlm.nih.gov/20095453/) |
| McGhee and Steele review | Use the review to identify measurement limitations and cohort diversity. The review summarizes studies and does not supply a new validation trajectory. [Review](https://journals.physiology.org/doi/10.1152/physiol.00024.2019) |
| Multi-component running FEM study | This is a candidate source for mesh and motion data. The authors state that supporting data are available upon reasonable request. Project-specific reuse and participant permission would need to be confirmed before registration. [Article and availability statement](https://link.springer.com/article/10.1007/s10237-024-01862-2) |
| BioCV general motion capture | Its distributor offers data by request under stated ethics conditions. Matching chest landmark correspondence and permission for the project's use would need to be verified before it could contribute to the test matrix. [Dataset record](https://researchdata.bath.ac.uk/1258/) |

The repository has no licensed independent 19-point FEM or adult motion trajectories for this evaluation and no FEM solver. The next collection priorities are walk, run, stop, and turn, with clear high- and low-support reference data and independent shape groups. Jump or landing, arm raise, and posture changes follow. New human accuracy claims and recalibration for new shapes, tissue properties, or modes remain gated on matching independent data. The experimental models are for animation and engineering checks.
