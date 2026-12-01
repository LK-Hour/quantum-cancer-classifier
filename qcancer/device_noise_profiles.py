"""Device-like noise profiles for the simulator.

Rounded, approximate public figures (median two-qubit gate error, one-qubit gate error, readout error).
Real calibrations change daily and differ per qubit, and real chips add effects we do not model
(idle decoherence, crosstalk, extra SWAP gates when the CNOT ring does not match the chip's wiring),
so these numbers give an optimistic *simulation* of each device, not a run on the hardware.
"""

DEVICES = [
    {"id": "ideal", "name": "Ideal simulator", "tech": "no noise", "p2": 0.0, "p1": 0.0, "readout": 0.0},
    {"id": "quantinuum_h2", "name": "Quantinuum H2", "tech": "trapped ion", "p2": 0.0012, "p1": 0.00003, "readout": 0.0015},
    {"id": "ibm_heron", "name": "IBM Heron", "tech": "superconducting", "p2": 0.003, "p1": 0.00025, "readout": 0.012},
    {"id": "google_willow", "name": "Google Willow", "tech": "superconducting", "p2": 0.0033, "p1": 0.00035, "readout": 0.0077},
    {"id": "ionq_aria", "name": "IonQ Aria", "tech": "trapped ion", "p2": 0.006, "p1": 0.0005, "readout": 0.005},
    {"id": "ibm_eagle", "name": "IBM Eagle", "tech": "superconducting", "p2": 0.008, "p1": 0.0003, "readout": 0.015},
    {"id": "nisq_2019", "name": "Early NISQ chip (~2019)", "tech": "superconducting", "p2": 0.02, "p1": 0.002, "readout": 0.04},
]
