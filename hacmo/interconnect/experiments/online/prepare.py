"""Locate and verify the per-cell communication traces from ae/run_full.sh tp2."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOPOLOGIES = ("16w_4x4_rail_500", "4w_8x8_rail_900")
PREFIXES = ("supernode_moe", "supernode_moe_step_wall_control")

# SHA-256 over the 512 binary SHA-256 digests in lexicographic filename order.
# These fingerprints cover the exact data and control ETs of the online replay.
_EXPECTED = {
    ("16w_4x4_rail_500", 16): "493fc0202a3e746d9650c5bd545bd9670500e0cc719dfef2c37a985f143b72c7",
    ("16w_4x4_rail_500", 32): "bb435d04921d84f36224feb366b19c31ab3b53479169fc9698b058116d242a39",
    ("16w_4x4_rail_500", 64): "866b7a5e27f886460bedbcd1593b2a316434f20002bfaba9af56e73547ead0a7",
    ("16w_4x4_rail_500", 128): "c5110fb188ed3b48580fb8c6e23aa5b9d939a7bc82ba5aacbc972ece86df571d",
    ("4w_8x8_rail_900", 16): "9e1705e44cc2946adebf0493fe25f44eb297a56ab0d6a089ccdc0e7293c15804",
    ("4w_8x8_rail_900", 32): "2432aaedce05e3edce1fcfc914bf2bce30c855be15dd864763a66f0f60a4b771",
    ("4w_8x8_rail_900", 64): "31c904ab7adc9b8605bb8303b427d1873352c6650e4dfe271d6e3d9415204667",
    ("4w_8x8_rail_900", 128): "64eb012c54fbf5accba9c408ba5d7a07acb3f3c35e7a6f7c61f5e1b6c778070a",
}


def trace_dir(tp2, topology, batch):
    return (
        Path(tp2).resolve() / "runs" / topology / f"bpd{batch}"
        / "high_drift_uniform_pool_law_math_elem_human_aging"
        / "supernode_astra_tail16" / topology / "seed17"
        / f"ours_dynamic_bpd{batch}_gb{256 * batch}_communication_only" / "traces"
    )


def fingerprint(directory):
    """Hash all data and control traces in stable filename order."""
    names = sorted(f"{prefix}.{rank}.et" for prefix in PREFIXES for rank in range(256))
    if sorted(p.name for p in directory.glob("*.et")) != names:
        raise ValueError(f"Expected 512 traces in {directory}")
    digest = hashlib.sha256()
    for name in names:
        digest.update(hashlib.sha256((directory / name).read_bytes()).digest())
    return digest.hexdigest()


def verify(tp2, jobs):
    def check(cell):
        directory = trace_dir(tp2, *cell)
        if fingerprint(directory) != _EXPECTED[cell]:
            raise ValueError(f"TP2 trace checksum mismatch in {directory}. Run bash ae/run_full.sh tp2.")

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(check, _EXPECTED))
    print("Verified 4096 TP2 data and control traces across eight cells.")
