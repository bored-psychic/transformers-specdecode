def avg(xs):
    return sum(xs) / len(xs)


def print_summary(title: str, totals: dict, methods: list[tuple[str, str]], label_width: int):
    """Prints one row per (label, key) in methods, relative to totals["base"]."""
    base_avg = avg(totals["base"]["tps"])
    print(f"\n=== {title} ===")
    print(f"{'Method':<{label_width}} | {'Speed':>9} | {'Speedup':>7} | {'Avg Tau':>7} | {'Draft ms':>8} | {'Verify ms':>9}")
    print("-" * (label_width + 54))
    print(f"{'Standalone 4B Baseline':<{label_width}} | {base_avg:6.2f} t/s |   1.00x |    1.00 |     0.00 | {1000/base_avg:9.2f}")
    for label, key in methods:
        sp = avg(totals[key]["tps"])
        print(
            f"{label:<{label_width}} | {sp:6.2f} t/s | {sp/base_avg:6.2f}x | "
            f"{avg(totals[key]['tau']):7.2f} | {avg(totals[key]['draft']):8.2f} | {avg(totals[key]['verify']):9.2f}"
        )
