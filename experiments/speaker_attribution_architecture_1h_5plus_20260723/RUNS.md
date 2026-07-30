# Run log

## Frozen holdout registration

Before any inference from architecture v1, the official fixed-revision RTTM metadata was
inspected and the new holdout was frozen as:

- `20200707_L_R001S01C01`, annotated endpoint `1947.5181`, seven speakers;
- `20200707_L_R001S02C01`, annotated endpoint `1802.4268`, the identical seven speakers;
- cumulative annotated endpoint `3749.9449` seconds.

The complete 2020-07-07 meeting group is distinct from the previously used 2020-07-06
group. No holdout audio had been downloaded and no MOSS, Fluid, WeSpeaker, transformation,
or scorer had run when `holdout_selection.json` was written.

Source RTTM SHA-256:

- `20200707_L_R001S01C01.rttm`:
  `b7ebfa1cfbbe655fbc58a4da7790747f540d8fcadd7686c77be346d5a7fd7cca`
- `20200707_L_R001S02C01.rttm`:
  `4798b01197efef6dce2dd142b9878acefc95d00dc86204593f48cabc6d18a5c5`

Frozen hashes at registration:

- `configs/primary.json`:
  `d4858eee8264a8f93de9de79c7dfc7e00698b4ed3515d14073cc1c98ce7baede`
- `SPEC.md`:
  `a9b4640e9f98ca151ef537c4a66e89b8c063ded16df78fbeabe582268a33bb42`
- `configs/architecture_v1.json`:
  `425d0f6dbc1772ee7e4efb20c1fe1a4d68b927f5683f59b67aab3da48fb3f57e`

Development commands and the single final command will be appended after the runner is
implemented and its code/config hashes are frozen.
