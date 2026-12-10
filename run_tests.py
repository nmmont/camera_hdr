import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "tests"))

import test_burst_hdr as tb

if __name__ == "__main__":
    print("Running test_cfa_validation_and_roundtrip...")
    tb.test_cfa_validation_and_roundtrip()
    print("Passed.")

    print("Running test_single_frame_wiener_identity...")
    tb.test_single_frame_wiener_identity()
    print("Passed.")

    print("Running test_wiener_ghost_suppression...")
    tb.test_wiener_ghost_suppression()
    print("Passed.")

    print("Running test_laplacian_exposure_fusion_and_roi...")
    tb.test_laplacian_exposure_fusion_and_roi()
    print("Passed.")

    print("\nAll unit tests PASSED successfully!")
