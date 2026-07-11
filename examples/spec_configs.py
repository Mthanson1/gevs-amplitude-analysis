"""
Example PSD breakpoint sets.

Each spec is a list of (frequency_hz, psd_level) tuples. Add your own
spec here (or in your own file) to run the pipeline against a PSD other
than NASA GEVS -- e.g. a launch-vehicle-specific random vibration spec,
or an MIL-STD-810 profile.
"""

# NASA GEVS Table 2.4-3 (payload mass < 22.7 kg). Overall level: 14.1 gRMS.
GEVS_22_7KG = [
    (20.0, 0.026),
    (50.0, 0.16),
    (800.0, 0.16),
    (2000.0, 0.026),
]

# Illustrative alternate spec (NOT an official standard) to demonstrate
# that the pipeline works with any breakpoint set, not just GEVS. Loosely
# modeled on a heavier-payload style profile with a lower flat level.
EXAMPLE_ALTERNATE_SPEC = [
    (20.0, 0.013),
    (80.0, 0.08),
    (500.0, 0.08),
    (2000.0, 0.013),
]
