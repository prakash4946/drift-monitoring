
"""Run the drift monitor end-to-end on synthetic windows.

Writes results.json with the detector evaluation over 60 labelled
simulated windows plus a per-feature report for one strongly drifted
window and one clean window.
"""
import json
from pathlib import Path

from src.data import make_reference, make_window, simulate_windows
from src.drift import evaluate_detector, feature_report, window_alerts


def main() -> None:
    reference = make_reference(n=4000, seed=7)
    windows = simulate_windows(n_windows=60, window_size=600, seed=123)
    evaluation = evaluate_detector(reference, windows)

    drifted = make_window(n=600, seed=999, drift=0.85)
    clean = make_window(n=600, seed=998, drift=0.0)
    drifted_report = feature_report(reference, drifted)
    clean_report = feature_report(reference, clean)

    results = {
        "data": "synthetic (simulated product-analytics features)",
        "reference_rows": len(reference),
        "simulated_windows": len(windows),
        "window_size": 600,
        "detector_evaluation": evaluation,
        "example_drifted_window": {
            "drift_strength": 0.85,
            "alert_fired": bool(window_alerts(reference, drifted)),
            "features": drifted_report.to_dict(orient="records"),
        },
        "example_clean_window": {
            "alert_fired": bool(window_alerts(reference, clean)),
            "max_psi": float(clean_report["psi"].max()),
            "features": clean_report.to_dict(orient="records"),
        },
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print("Detector over 60 simulated windows:", evaluation)
    print("\nDrifted window (strength 0.85) report:")
    print(drifted_report.to_string(index=False))
    print("\nClean window max PSI:", results["example_clean_window"]["max_psi"],
          "| alert fired:", results["example_clean_window"]["alert_fired"])
    print("\nWrote results.json")


if __name__ == "__main__":
    main()
