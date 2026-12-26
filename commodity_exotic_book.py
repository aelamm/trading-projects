"""Commodity barrier and rainbow option book. All market paths are synthetic."""
import numpy as np
import pandas as pd
from scipy.stats import norm

DAYS = 252
INITIAL_SPOTS = np.array([78., 2650., 4.])
INITIAL_VOLS = np.array([.25, .15, .20])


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


def correlation_matrix(corr):
    """Build or validate a positive definite 3x3 correlation matrix."""
    if np.isscalar(corr):
        matrix = np.full((3, 3), corr, dtype=float)
        np.fill_diagonal(matrix, 1)
    else:
        matrix = np.asarray(corr, dtype=float)
    if (matrix.shape != (3, 3) or not np.allclose(matrix, matrix.T)
            or not np.allclose(np.diag(matrix), 1)
            or np.min(np.linalg.eigvalsh(matrix)) <= 0):
        raise ValueError("Correlation must be symmetric, positive definite with unit diagonal.")
    return matrix


def rainbow_mc(spots=(78,2650,4), sigmas=(.25,.15,.20), corr=.5,
               r=.02, t=1, n=2000, steps=63, seed=22, z=None,
               reference=None, payoff_notional=100000):
    """Best-of call on relative returns, in dollars per note."""
    if reference is None:
        reference = INITIAL_SPOTS
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (3,) or np.min(reference) <= 0:
        raise ValueError("Three positive reference spots required.")
    if z is None:
        z = shocks(n, steps, 3, seed)
    matrix = correlation_matrix(corr)
    cholesky = np.linalg.cholesky(matrix)
    correlated_shocks = z @ cholesky.T
    # Only terminal prices enter the European best-of payoff.
    # The sum of shocks preserves the terminal GBM distribution.
    spots = np.asarray(spots, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    if spots.shape != (3,) or sigmas.shape != (3,) or min(spots) <= 0 or min(sigmas) < 0 or t <= 0:
        raise ValueError("Three positive spots, nonnegative volatilities and positive maturity required.")
    terminal_z = correlated_shocks.sum(axis=1) / np.sqrt(z.shape[1])
    terminal = spots * np.exp((r-sigmas**2/2)*t + sigmas*np.sqrt(t)*terminal_z)
    returns = terminal / reference - 1
    best_return = returns.max(axis=1)
    payoffs = payoff_notional * np.maximum(best_return, 0)
    result = mc_statistics(np.exp(-r*t)*payoffs, z)
    result["expected_payoff"] = float(payoffs.mean())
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


def rainbow_greeks(spots, sigmas, corr, r, t, z,
                   reference=(78,2650,4), payoff_notional=100000):
    """Individual spot deltas, cross-gamma and parallel vega."""
    spots = np.asarray(spots, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)

    def price(s, v):
        return rainbow_mc(s, v, corr, r, t, z=z,
                          reference=reference, payoff_notional=payoff_notional)["price"]

    base = price(spots, sigmas)
    bump = .005*spots
    delta = np.zeros(3)
    gamma = np.zeros(3)
    cross = np.zeros((3, 3))

    # Bump one spot at a time.
    moves = np.diag(bump)
    for i in range(3):
        up = price(spots+moves[i], sigmas)
        down = price(spots-moves[i], sigmas)
        delta[i] = (up-down)/(2*bump[i])
        gamma[i] = (up-2*base+down)/bump[i]**2
        cross[i, i] = gamma[i]

    # Four prices for each mixed second derivative.
    for i in range(3):
        for j in range(i+1, 3):
            pp = price(spots+moves[i]+moves[j], sigmas)
            pm = price(spots+moves[i]-moves[j], sigmas)
            mp = price(spots-moves[i]+moves[j], sigmas)
            mm = price(spots-moves[i]-moves[j], sigmas)
            cross[i, j] = cross[j, i] = (pp-pm-mp+mm)/(4*bump[i]*bump[j])

    # Parallel volatility sensitivity, not three separate vegas.
    # Use a forward bump if a central bump would give negative volatility.
    b = .005
    if np.min(sigmas) >= b:
        vega = (price(spots, sigmas+b)-price(spots, sigmas-b))/(2*b)
    else:
        vega = (price(spots, sigmas+b)-base)/b
    return dict(delta=delta, gamma=gamma, cross_gamma=cross, vega_parallel=vega)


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


def book_hedge(barrier_qty, rainbow_qty, barrier_g, rainbow_g, vanilla, hedge_vega):
    """Offset parallel vega with oil calls, then hedge all three deltas."""
    # 1,000 barrels per oil barrier contract.
    oil_units = barrier_qty*1000
    book_vega = oil_units*barrier_g["vega"] + rainbow_qty*rainbow_g["vega_parallel"]
    vanilla_qty = 0.0
    if hedge_vega and vanilla["vega"] > 1e-8:
        vanilla_qty = -book_vega/vanilla["vega"]

    book_delta = rainbow_qty*rainbow_g["delta"].copy()
    book_delta[0] += oil_units*barrier_g["delta"]
    book_delta[0] += vanilla_qty*vanilla["delta"]
    return -book_delta, vanilla_qty


def move_market(spot, vols, cholesky, rng, barrier, knocked):
    """Simulate daily commodity returns and intraday oil barrier observations."""
    spot = spot.copy()
    daily_z = cholesky @ rng.standard_normal(3)
    # The four oil shocks sum to twice its daily normal shock.
    oil_z = rng.standard_normal(4)
    oil_z = oil_z-oil_z.mean()+daily_z[0]/2
    dt = 1/(DAYS*4)
    for shock in oil_z:
        spot[0] *= np.exp((.02-vols[0]**2/2)*dt+vols[0]*np.sqrt(dt)*shock)
        knocked = knocked or spot[0] >= barrier
    spot[1:] *= np.exp((.02-vols[1:]**2/2)/DAYS + vols[1:]*daily_z[1:]/np.sqrt(DAYS))
    return spot, knocked


def simulate_book(days=21, n=1200, seed=17, spike_day=10, vol_multiplier=2.,
                  corr=.5, barrier=100., barrier_strike=78.,
                  rainbow_notional=100000, barrier_contracts=-20,
                  rainbow_contracts=-4, cost_bps=1., hedge_vega=True):
    """Daily book marking, persistent volatility shock and staged unwind."""
    rng = np.random.default_rng(seed)
    cholesky = np.linalg.cholesky(correlation_matrix(corr))
    mark_z = shocks(n, 63, 3, seed+100)
    spot = INITIAL_SPOTS.copy()
    knocked = spot[0] >= barrier
    qb, qr = float(barrier_contracts), float(rainbow_contracts)
    shares = np.zeros(3)
    vanilla_qty = total = 0.
    previous = None
    rows = []

    for day in range(days+1):
        # The volatility shock persists after spike_day.
        vols = INITIAL_VOLS * (vol_multiplier if day >= spike_day else 1)
        if day > 0:
            spot, knocked = move_market(spot, vols, cholesky, rng, barrier, knocked)
        t = max(1/DAYS, 1-day/DAYS)

        # Mark instruments and compute sensitivities.
        oil_z = mark_z[:, :, :1]
        b = barrier_mc(spot[0], barrier_strike, barrier, .02, t, vols[0], z=oil_z, knocked=knocked)
        bg = barrier_greeks(spot[0], barrier_strike, barrier, .02, t, vols[0], oil_z, knocked)
        r = rainbow_mc(spot, vols, corr, .02, t, z=mark_z, reference=INITIAL_SPOTS, payoff_notional=rainbow_notional)
        rg = rainbow_greeks(spot, vols, corr, .02, t, mark_z, INITIAL_SPOTS, rainbow_notional)
        vanilla = vanilla_call(spot[0], barrier_strike, .02, t, vols[0])

        # P&L on prior-day holdings, before rebalancing.
        pnl = 0.0
        if previous is not None:
            pnl = qb*1000*(b["price"]-previous["barrier_price"])
            pnl += qr*(r["price"]-previous["rainbow_price"])
            pnl += float(shares @ (spot-previous["spot"]))
            pnl += vanilla_qty*(vanilla["price"]-previous["vanilla_price"])

        # Unwind 20% of the initial book each day.
        target_qb, target_qr = qb, qr
        if day >= spike_day and max(vols) > .30:
            fraction = max(0., 1-(day-spike_day+1)/5)
            target_qb = barrier_contracts*fraction
            target_qr = rainbow_contracts*fraction

        # Hedge the remaining book and deduct turnover costs.
        target_shares, target_vanilla = book_hedge(target_qb, target_qr, bg, rg, vanilla, hedge_vega)
        turnover = float(np.abs(target_shares-shares) @ spot)
        turnover += abs(target_qb-qb)*1000*b["price"]
        turnover += abs(target_qr-qr)*r["price"]
        turnover += abs(target_vanilla-vanilla_qty)*vanilla["price"]
        fee = turnover*cost_bps/10000
        total += pnl-fee

        rows.append(dict(day=day, oil=spot[0], gold=spot[1], copper=spot[2],
                         oil_vol=vols[0], barrier_price=b["price"], rainbow_price=r["price"],
                         barrier_delta=bg["delta"], rainbow_delta_oil=rg["delta"][0],
                         rainbow_delta_gold=rg["delta"][1], rainbow_delta_copper=rg["delta"][2],
                         barrier_vega=bg["vega"], rainbow_vega=rg["vega_parallel"],
                         barrier_contracts=target_qb, rainbow_contracts=target_qr,
                         hedge_oil=target_shares[0], hedge_gold=target_shares[1],
                         hedge_copper=target_shares[2], vanilla_hedge=target_vanilla,
                         rainbow_cross_gamma_og=rg["cross_gamma"][0,1],
                         daily_pnl=pnl-fee, cumulative_pnl=total, transaction_cost=fee,
                         knocked_out=knocked,
                         unwound_pct=1-abs(target_qr/rainbow_contracts) if rainbow_contracts else 0))
        previous = dict(spot=spot.copy(), barrier_price=b["price"],
                        rainbow_price=r["price"], vanilla_price=vanilla["price"])
        qb, qr = target_qb, target_qr
        shares, vanilla_qty = target_shares, target_vanilla
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Rainbow:", rainbow_mc())
    results = simulate_book()
    print(results[["day","unwound_pct","cumulative_pnl"]].tail().to_string(index=False))
