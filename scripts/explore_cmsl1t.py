"""Prints the structure of the CERN/anomaly_detection_cmsl1t dataset (configs, features, first rows of one zero-bias run and one signal)."""
from datasets import load_dataset, get_dataset_config_names

REPO_CANDIDATES = ["CERN/anomaly_detection_cmsl1t", "podagiu/anomaly_detection_cmsl1t"]

repo_id = None
for candidate in REPO_CANDIDATES:
    try:
        configs = get_dataset_config_names(candidate)
        repo_id = candidate
        print(f"Resolved repo: {repo_id}")
        print(f"Configs ({len(configs)}): {configs[:10]} ...")
        break
    except Exception as e:
        print(f"{candidate} failed: {e}")

if repo_id is None:
    raise SystemExit("Neither repo id resolved -- check network/auth.")

zb = load_dataset(repo_id, "ZB_run396102", split="train[:1000]")
print("\n--- ZB_run396102 (first 1000 rows) ---")
print(zb)
print(zb.features)

row0 = zb[0]
for k, v in row0.items():
    print(f"{k}: {type(v).__name__}", v if not isinstance(v, list) else v[:5])

sig = load_dataset(repo_id, "VBFHto2Tau_Par-MH-125", split="validation[:1000]")
print("\n--- VBFHto2Tau_Par-MH-125 (first 1000 rows, validation) ---")
print(sig)
print(sig[0].keys())
