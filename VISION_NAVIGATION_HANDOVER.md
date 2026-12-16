# Tello Vision Navigation - Final Handover

Amila Iresh | Oamk Product Design and Implementation | November-December 2026

## Implementation

- Black-tape path detection and directional geometry analysis.
- ArUco landmarks, native mission pads and multi-scale dual-template tracking.
- Camera calibration, proportional and proportional-derivative (PD) feedback,
  visual velocity estimation, deadbands and bounded RC correction.
- Recorded telemetry, visual observations and RC dispatch logs.

## Source and evidence

The primary final experimental controller is tello_pad1_to_pad3.py.
Historical baselines, supporting algorithms and experimental controllers are
retained. The selected records contain 39 CSV logs and 91 images, including
10 path images already tracked on the preceding branch. See
[the evidence manifest](vision_navigation_evidence_manifest.json) for the
original file sizes and SHA-256 digests of the Git blobs. The handover
does not include the entire experimental workspace.

## Results and limitations

Six final flight records contain takeoff, home-hover and landing phases.
None demonstrates sustained stable autonomous hovering or complete mission
execution. Takeoff drift, inconsistent measurements and ineffective
correction remained unresolved. The records do not establish a specific
hardware or firmware fault. RC dispatch logs are not motor acknowledgments;
image-space convergence is not independent physical position ground truth.

Further drone work was discontinued and table-identification switches were
proposed as an alternative for the final demonstration.

## Offline validation

The archived source files were checked against the Git index, ignoring
only CRLF/LF differences. The 130 selected evidence blobs were checked
byte-for-byte via SHA-256; source syntax and four original PD arithmetic
checks were validated without connecting to a drone.

The separate [offline portfolio](https://github.com/amilawedikkara/tello-vision-navigation)
passed 27 unit tests on Windows and provides recorded-data replay and image
analysis. These checks do not demonstrate flight performance. Original
flight scripts are experimental, may issue motor commands, and should not
be run as a software demonstration.
