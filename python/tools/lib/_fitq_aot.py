"""Native FITQ marker order and row-scale ABI shared by the offline exporters."""

# The mixed compiler uses None for the non-Q t4 tier. Keep marker identity
# through planning. A half-step marker is not a packed (version, K) tuple.
FITQ_Q_CODES = {
    1022: "fitq_q2k2", 1023: "fitq_q2k3", 1032: "fitq_q3k2", 1033: "fitq_q3k3",
    10325: "fitq_q3k2p5", 10235: "fitq_q2k3p5", 4: None,
    10345: "fitq_q3k4p5", 1035: "fitq_q3k5", 1046: "fitq_q4k6",
}
FITQ_K4_PAIR = (4, 1046)
FITQ_NATIVE_PAIRS = (
    (10325, 10235), (10235, 4), (10235, 10345),
    (4, 10345), (4, 1035), (10345, 1035),
)
FITQ_Q_BITS = ((1032, 1033), (1022, 1023), *FITQ_NATIVE_PAIRS)
# Mirror exl3_storage::tier_tag. The two historical pairs have abbreviated tags.
FITQ_NATIVE_TAGS = {
    pair: "".join((FITQ_Q_CODES[key] or str(key)).removeprefix("fitq_") for key in pair)
    for pair in (*FITQ_NATIVE_PAIRS, FITQ_K4_PAIR)
}


def validate_srow(codebook, bits, width):
    """An absent width denotes the original FP16 ABI. Never infer it from tile bytes."""
    if width is not None and (codebook != "fitq" or type(width) is not int or width not in (2, 4)):
        raise ValueError("fitq_srow_bytes requires a FITQ package with 2 or 4 bytes per row")
    if codebook == "fitq" and tuple(bits) in FITQ_NATIVE_TAGS and width is None:
        raise ValueError("native FITQ pairs require an explicit fitq_srow_bytes")


if __name__ == "__main__":
    # CMake configures before SparkInfer or a CUDA runtime is available.
    import sys

    tiers = {tag: pair for pair, tag in FITQ_NATIVE_TAGS.items()}
    if len(sys.argv) != 2 or sys.argv[1] not in tiers:
        raise SystemExit("expected a native FITQ tier tag")
    print(*tiers[sys.argv[1]], sep=";")
