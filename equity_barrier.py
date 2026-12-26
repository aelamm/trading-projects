"""Equity barrier pricing and hedging. All market paths are synthetic."""
import numpy as np
import pandas as pd
from scipy.stats import norm

DAYS = 252


def shocks(n=2000, steps=63, dim=1, seed=42):
    """Antithetic normal shocks, ordered in pairs Z and -Z."""
    if n < 2 or steps < 1 or dim < 1:
        raise ValueError("At least two paths, one step and one asset are required.")
    half = int(np.ceil(n / 2))
    random = np.random.default_rng(seed)
    z = random.standard_normal((half, steps, dim))
    return np.concatenate([z, -z], axis=0)


def gbm_paths(s0, sigma, r, t, z, q=0):
    """Simulate lognormal paths under risk-neutral GBM."""
    s0 = np.asarray(s0, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    n, steps, dim = z.shape
    if len(s0) != dim or len(sigma) != dim:
        raise ValueError("Supply one spot and volatility per asset.")
    if min(s0) <= 0 or min(sigma) < 0 or t <= 0:
        raise ValueError("Spot and maturity must be positive; volatility cannot be negative.")
    dt = t / steps
    drift = (r - q - sigma**2 / 2) * dt
    diffusion = sigma * np.sqrt(dt) * z
    log_returns = drift + diffusion

    # Cumulate log returns before exponentiating.
    future_prices = s0 * np.exp(np.cumsum(log_returns, axis=1))
    first_column = np.broadcast_to(s0, (n, 1, dim))
    return np.concatenate([first_column, future_prices], axis=1)


def mc_statistics(discounted_payoffs, z):
    """Monte Carlo estimate and standard error from independent pair means."""
    payoffs = np.asarray(discounted_payoffs, dtype=float)
    n = len(payoffs)
    half = n // 2
    # One independent observation per antithetic pair.
    paired = n % 2 == 0 and np.array_equal(z[:half], -z[half:])
    independent = (payoffs[:half] + payoffs[half:]) / 2 if paired else payoffs
    price = float(payoffs.mean())
    stderr = float(independent.std(ddof=1) / np.sqrt(len(independent))) if len(independent) > 1 else float("nan")
    return {
        "price": price, "stderr": stderr,
        "ci_low": price - 1.96 * stderr, "ci_high": price + 1.96 * stderr,
    }


def bridge_survival(paths, barrier, sigma, t):
    """Conditional continuous upper-barrier survival probability."""
    left = paths[:, :-1]
    right = paths[:, 1:]
    safe = (left < barrier) & (right < barrier)
    if sigma == 0:
        return safe.all(axis=1).astype(float)
    dt = t / (paths.shape[1] - 1)
    a = np.maximum(np.log(barrier / left), 0)
    b = np.maximum(np.log(barrier / right), 0)
    # Use expm1 for accuracy near the barrier.
    survive = -np.expm1(-2*a*b / (sigma**2*dt))
    survive = np.where(safe, survive, 0.0)
    return survive.prod(axis=1)


def barrier_mc(s=100, k=100, barrier=120, r=.02, t=1., sigma=.25,
               n=2000, steps=63, seed=42, z=None, knocked=False):
    """Price per unit of an up-and-out call without rebate."""
    if min(s, k, barrier, t) <= 0 or sigma < 0:
        raise ValueError("Invalid option inputs.")
    if knocked or s >= barrier:
        return {"price": 0., "stderr": 0., "ci_low": 0., "ci_high": 0.,
                "ko_probability": 1.}
    if z is None:
        z = shocks(n, steps, 1, seed)

    paths = gbm_paths([s], [sigma], r, t, z)[:, :, 0]
    survival = bridge_survival(paths, barrier, sigma, t)
    call_payoff = np.maximum(paths[:, -1] - k, 0)
    discounted_payoff = np.exp(-r*t) * call_payoff * survival
    result = mc_statistics(discounted_payoff, z)
    result["ci_low"] = max(0, result["ci_low"])
    result["ko_probability"] = float(1 - survival.mean())
    return result


def barrier_greeks(s, k, barrier, r, t, sigma, z, knocked=False):
    """Finite differences with common random numbers."""
    if knocked or s >= barrier:
        return {"delta": 0., "gamma": 0., "vega": 0.}

    def price(spot, vol):
        return barrier_mc(spot, k, barrier, r, t, vol, z=z)["price"]

    # Keep the spot bump below the barrier and above zero.
    h = min(max(.002*s, .01), .20*(barrier-s), .49*s)
    b = max(.002, sigma*.02)
    low_vol = max(0, sigma-b)
    base = price(s, sigma)
    up = price(s+h, sigma)
    down = price(s-h, sigma)
    delta = (up-down)/(2*h)
    gamma = (up-2*base+down)/h**2
    vega = (price(s, sigma+b)-price(s, low_vol))/(sigma+b-low_vol)
    return {"delta": delta, "gamma": gamma, "vega": vega}


def vanilla_call(s, k, r, t, sigma):
    """Black-Scholes call without dividends; vega per unit volatility."""
    if t <= 0:
        return {"price": max(s-k, 0), "delta": float(s > k), "vega": 0.0}
    if sigma <= 0:
        forward = s * np.exp(r*t)
        return {"price": np.exp(-r*t)*max(forward-k, 0),
                "delta": float(forward > k), "vega": 0.0}
    d1 = (np.log(s/k) + (r + sigma**2/2)*t) / (sigma*np.sqrt(t))
    d2 = d1 - sigma*np.sqrt(t)
    price = s*norm.cdf(d1) - k*np.exp(-r*t)*norm.cdf(d2)
    delta = norm.cdf(d1)
    vega = s*norm.pdf(d1)*np.sqrt(t)
    return {"price": float(price), "delta": float(delta), "vega": float(vega)}


def hedge_positions(option_qty, exotic, vanilla, hedge_vega=True):
    """Neutralise vega first, then delta."""
    option_hedge = 0.0
    if hedge_vega and vanilla["vega"] > 1e-8:
        option_hedge = -option_qty*exotic["vega"]/vanilla["vega"]
    stock_hedge = -option_qty*exotic["delta"] - option_hedge*vanilla["delta"]
    return stock_hedge, option_hedge


def simulate_barrier_hedge(days=21, s0=100, k=100, barrier=120, r=.02, t=1,
                           sigma=.25, n=2000, seed=31, contracts=-1000,
                           cost_bps=1., hedge_vega=True):
    """Daily marking, P&L and rebalancing of a short barrier position."""
    rng = np.random.default_rng(seed)
    z = shocks(n, 63, 1, seed+10)  # Reuse pricing shocks at every mark.
    spot = s0
    knocked = s0 >= barrier
    stock_qty = vanilla_qty = total = 0.0
    previous = None
    rows = []

    for day in range(days+1):
        # Four observed market prices per trading day.
        if day > 0:
            dt = 1/(DAYS*4)
            for shock in rng.standard_normal(4):
                spot *= np.exp((r-sigma**2/2)*dt + sigma*np.sqrt(dt)*shock)
                if spot >= barrier:
                    knocked = True
        remaining = max(t-day/DAYS, 1/DAYS)

        # Reprice the exotic and hedge instrument.
        exotic = barrier_mc(spot, k, barrier, r, remaining, sigma, z=z, knocked=knocked)
        greeks = barrier_greeks(spot, k, barrier, r, remaining, sigma, z, knocked)
        vanilla = vanilla_call(spot, k, r, remaining, sigma)

        # Mark yesterday's positions.
        pnl = 0.0
        if previous is not None:
            pnl = contracts*(exotic["price"]-previous["barrier_price"])
            pnl += stock_qty*(spot-previous["spot"])
            pnl += vanilla_qty*(vanilla["price"]-previous["vanilla_price"])

        # Rebalance and deduct turnover costs.
        target_stock, target_vanilla = hedge_positions(contracts, greeks, vanilla, hedge_vega)
        turnover = abs(target_stock-stock_qty)*spot
        turnover += abs(target_vanilla-vanilla_qty)*vanilla["price"]
        cost = turnover * cost_bps/10000
        total += pnl-cost
        row = dict(day=day, spot=spot, barrier_price=exotic["price"],
                   vanilla_price=vanilla["price"], delta=greeks["delta"],
                   gamma=greeks["gamma"], vega=greeks["vega"],
                   knock_out_prob=exotic["ko_probability"], knocked_out=knocked,
                   stock_hedge=target_stock, vanilla_hedge=target_vanilla,
                   daily_pnl=pnl-cost, cumulative_pnl=total, cost=cost)
        rows.append(row)
        previous = row
        stock_qty, vanilla_qty = target_stock, target_vanilla
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Pricing:", barrier_mc(n=10000, seed=42))
    results = simulate_barrier_hedge()
    print(results[["day","spot","cumulative_pnl"]].tail().to_string(index=False))
