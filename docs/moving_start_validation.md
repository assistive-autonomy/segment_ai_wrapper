# Moving-start SLAM and deskew validation

The reported rear-cloud distortion was traced to the source FAST_LIO
trajectory, rather than to a reversed uploader transform or point-time sign.
The recording begins while driving and turning. The old headless initializer
treated the initial turn rate as gyroscope bias, dynamic acceleration as
gravity, and the initial vehicle velocity as zero.

The headless-only correction uses the recorded IMU attitude for gravity,
a zero initial gyro-bias prior, and an optional recent `/vehicle/twist`
measurement transformed to the IMU origin, including its rotational lever
arm. It retains the stationary fallback with a warning when attitude is
unavailable. The live FAST_LIO node and its installed executable are unchanged;
the headless YAML still requires only input/output bags and the config file.

## Focused validation

On the reported `2026_07_24-14_42_17_deanvillage_standrewsq_32` recording:

| Measurement | Old trajectory | Corrected trajectory | Independent reference |
| --- | ---: | ---: | ---: |
| Net yaw change | about 291 degrees | 5.57 degrees | recorded IMU about 3.2 degrees |
| Travel distance | 273.3 m | 166.1 m | GPS about 167 m |
| Median speed | 10.10 m/s | 6.57 m/s | GPS 6.48 m/s |
| Maximum speed | 20.24 m/s | 8.17 m/s | GPS 8.05 m/s |

All 248 input LiDAR frames produced result frames, registered clouds, and
map-to-body transforms: 3 bootstrap estimates and 245 optimized solutions.
All 43,744 original records were verified byte-identical, with their timestamps
and ordering preserved.

Frames 1, 88, and 248 preserve every finite original LiDAR point. Uploader
deskewed points agree with FAST_LIO's independently compensated registered
cloud to 1.8 cm and 2.3 cm at the 99th percentile for frames 88 and 248.
The bounded-window trajectory/IMU rotation disagreement decreased from
127.4 degrees to 1.28 degrees.

The uploader now checks relative rotation against the actual FAST_LIO IMU
over covered 2–10 second windows and rejects gross disagreement above
30 degrees before uploading assets. Missing or insufficient IMU coverage is
explicitly reported as unchecked. This is a corruption guard, not a guarantee
of localization accuracy. Results are recorded in sample metadata as
`lidar_trajectory_validation`.

## Limits and rerunning

Stationary-world deskew does not make the ego vehicle or other moving objects
stationary. Ego self-returns can split, and scan-boundary ground returns need
not form a closed ring: opposite ends of the sweep were measured from
different physical positions. Artificially closing this seam would distort
stationary objects. Moving buses cannot be fully corrected by ego motion alone.

The exported point clouds remain sensor-local; their Segments.ai `ego_pose`
is the matching world-from-sensor pose. Camera world poses reconstructed
independently from all four LiDARs agree within 0.059 mm. A vehicle-mounted
camera helper naturally moves; the viewer's follow-ego toggle still needs
visual confirmation with a newly uploaded corrected trajectory.

Use a new output folder and dataset when rerunning old moving-start results.
Their bags already contain the incorrect trajectory: changing camera geometry
or uploading those same bags cannot repair it. No existing remote sample or
dataset is deleted automatically.
