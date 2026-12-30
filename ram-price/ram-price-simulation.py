"""Toy model from "Your RAM Costs Nearly 6x More. Here's Why."

100 buyers want one memory stick each, but fewer sticks are for sale.
The price rises until enough buyers give up.

    e = how strongly buyers react to price
    e = 1.0  flexible: +1% price means about 1% fewer sticks bought
    e = 0.1  stubborn: +10% price means about 1% fewer sticks bought

Both values of e are assumptions, not measurements. Change them and see what happens.
"""

BUYERS = 100


def give_up_price(rank, e):
    """Price (1.0 = the starting price) at which buyer number `rank` walks away.

    Buyer 100 leaves first. When buyer 86 leaves, exactly 85 are left.
    """
    if rank == 1:
        return float("inf")
    return (BUYERS / (rank - 1)) ** (1 / e)


def buyers_left(price, e):
    """How many buyers are still willing to pay this price."""
    return sum(give_up_price(rank, e) > price for rank in range(1, BUYERS + 1))


def simulate(sticks, e, step=0.001):
    """Raise the price in small steps until there are no more buyers than sticks."""
    price = 1.0
    while buyers_left(price, e) > sticks:
        price += step
    return price


def formula(sticks, e):
    """The exact answer for a smooth crowd of buyers."""
    return (sticks / BUYERS) ** (-1 / e)


if __name__ == "__main__":
    print("85 sticks for 100 buyers\n")
    print(f"{'e':>5} {'simulated':>10} {'formula':>9}")
    for e in (1.0, 0.5, 0.2, 0.1):
        print(f"{e:>5} {simulate(85, e):>9.2f}x {formula(85, e):>8.2f}x")

    print("\nStubborn buyers (e = 0.1), different shortages\n")
    for sticks in (95, 90, 85, 80):
        print(f"{100 - sticks:>4}% short: {formula(sticks, 0.1):.1f}x the price")
