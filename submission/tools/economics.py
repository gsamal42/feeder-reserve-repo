"""Compute the illustrative, undiscounted utility pilot business case."""
from statistics import mean

CAPEX = (("Engineering", 4), ("Integration and security", 1.5),
         ("Validation and training", 1.5), ("Contingency", 1))
ANNUAL_OPEX = 3
AVOIDABLE_KWH = (250_000, 350_000, 400_000)
VALUE_PER_KWH = 2


def economics(value=VALUE_PER_KWH):
    capex = sum(cost for _, cost in CAPEX)
    gross = [kwh * value / 100_000 for kwh in AVOIDABLE_KWH]
    net = [-capex, *(saving - ANNUAL_OPEX for saving in gross)]
    # These cash flows have one initial outflow and positive inflows in the base case.
    irr = None
    if all(flow > 0 for flow in net[1:]):
        low, high = -.999, 10
        for _ in range(80):
            mid = (low + high) / 2
            npv = sum(flow / (1 + mid) ** i for i, flow in enumerate(net))
            if npv > 0:
                low = mid
            else:
                high = mid
        irr = (low + high) / 2
    cumulative, payback = net[0], None
    for year, flow in enumerate(net[1:], 1):
        if cumulative < 0 <= cumulative + flow:
            payback = year - 1 - cumulative / flow
            break
        cumulative += flow
    return {"gross": gross, "net": net, "roi": sum(net) / capex, "irr": irr,
            "payback": payback, "breakeven_gross_mean": capex / 3 + ANNUAL_OPEX,
            "breakeven_rate": (capex / 3 + ANNUAL_OPEX) * 100_000 / mean(AVOIDABLE_KWH)}


if __name__ == "__main__":
    print(economics())
    print(economics(1))
