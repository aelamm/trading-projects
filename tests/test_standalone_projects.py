"""Tests financiers et compatibilité des principaux outputs."""
import unittest
import numpy as np
from engines import models as m
from equity_barrier import mc_statistics
from equity_barrier import hedge_positions
from commodity_exotic_book import correlation_matrix, book_hedge
from callable_bond import calibrated_tree, BASE_CURVE

class FinanceTests(unittest.TestCase):
    def test_antithetic_and_gbm(self):
        z = m.shocks(101, 63, 1)
        self.assertEqual(z.shape, (102,63,1))
        np.testing.assert_array_equal(z[:51], -z[51:])
        p = m.gbm_paths([100],[.25],.02,1,z)
        self.assertEqual(p.shape, (102,64,1))
        np.testing.assert_array_equal(p[:,0,0],100)
        self.assertTrue((p > 0).all())

    def test_antithetic_ci(self):
        z = m.shocks(6,1,1)
        payoffs = np.array([3., 1., 6., 1., 3., 2.])
        stats = mc_statistics(payoffs,z)
        pairs = (payoffs[:3]+payoffs[3:])/2
        self.assertAlmostEqual(stats["stderr"], pairs.std(ddof=1)/np.sqrt(3))

    def test_barrier_price_and_ko(self):
        price = m.barrier_mc(n=10000, seed=42)
        self.assertAlmostEqual(price["price"], .7154242568468391, places=10)
        self.assertGreater(price["price"],0)
        self.assertLess(price["price"],m.vanilla_call(100,100,.02,1,.25)["price"])
        self.assertEqual(m.barrier_mc(s=120)["price"],0)
        self.assertEqual(m.barrier_mc(knocked=True)["price"],0)
        self.assertEqual(m.barrier_mc(s=120)["ko_probability"],1)

    def test_bridge_endpoints(self):
        p = np.array([[100,110],[100,120],[121,110]],dtype=float)
        survival = m.bridge_survival(p,120,.25,1)
        self.assertTrue(0 < survival[0] < 1)
        np.testing.assert_array_equal(survival[1:],0)

    def test_hedge_equations(self):
        g = {"delta": -.08, "vega": -4}
        v = {"delta": .55, "vega": 35}
        stock, qty = hedge_positions(-1000,g,v)
        self.assertAlmostEqual(-1000*g["vega"]+qty*v["vega"],0)
        self.assertAlmostEqual(-1000*g["delta"]+qty*v["delta"]+stock,0)

    def test_equity_pnl(self):
        df=m.simulate_barrier_hedge(days=4,n=256)
        np.testing.assert_allclose(df.daily_pnl.cumsum(),df.cumulative_pnl)
        self.assertTrue((df.cost>=0).all())
        for i in range(1,len(df)):
            yesterday,today=df.iloc[i-1],df.iloc[i]
            expected=-1000*(today.barrier_price-yesterday.barrier_price)
            expected+=yesterday.stock_hedge*(today.spot-yesterday.spot)
            expected+=yesterday.vanilla_hedge*(today.vanilla_price-yesterday.vanilla_price)
            self.assertAlmostEqual(expected-today.cost,today.daily_pnl)

    def test_correlation(self):
        c=correlation_matrix(.5)
        L=np.linalg.cholesky(c)
        np.testing.assert_allclose(L@L.T,c)
        with self.assertRaises(ValueError):
            correlation_matrix(-.6)

    def test_rainbow_deterministic(self):
        x=m.rainbow_mc(sigmas=(0,0,0),n=10)
        expected=100000*(1-np.exp(-.02))
        self.assertAlmostEqual(x["price"],expected,places=7)

    def test_rainbow_terminal_matches_full_paths(self):
        z=m.shocks(256,63,3,22)
        spots=np.array([78.,2650,4])
        vols=np.array([.25,.15,.20])
        L=np.linalg.cholesky(correlation_matrix(.5))
        paths=m.gbm_paths(spots,vols,.02,1,z@L.T)
        payoff=100000*np.maximum((paths[:,-1,:]/spots-1).max(axis=1),0)
        expected=np.exp(-.02)*payoff.mean()
        self.assertAlmostEqual(m.rainbow_mc(spots,vols,z=z)["price"],expected,places=8)

    def test_rainbow_cross_gamma(self):
        z=m.shocks(128,12,3,22)
        g=m.rainbow_greeks([78,2650,4],[.25,.15,.20],.5,.02,1,z)
        np.testing.assert_allclose(g["cross_gamma"],g["cross_gamma"].T)
        np.testing.assert_allclose(np.diag(g["cross_gamma"]),g["gamma"])

    def test_book_hedge(self):
        bg={"delta":-.1,"vega":-5.}
        rg={"delta":np.array([3.,4.,5.]),"vega_parallel":100.}
        v={"delta":.5,"vega":20.}
        s,q=book_hedge(-20,-4,bg,rg,v,True)
        np.testing.assert_allclose(s+np.array([-20000*bg["delta"]+q*v["delta"],0,0])-4*rg["delta"],0,atol=1e-10)
        self.assertAlmostEqual(-20000*bg["vega"]-4*rg["vega_parallel"]+q*v["vega"],0)

    def test_book_unwind(self):
        df=m.simulate_book(days=15,n=128)
        np.testing.assert_allclose(df.query("day >= 10 and day <= 14").unwound_pct,[.2,.4,.6,.8,1])
        self.assertEqual(df.iloc[-1].barrier_contracts,0)
        self.assertEqual(df.iloc[-1].rainbow_contracts,0)
        self.assertEqual(df.iloc[-1].hedge_oil,0)
        self.assertEqual(df.iloc[-1].vanilla_hedge,0)
        np.testing.assert_allclose(df.daily_pnl.cumsum(),df.cumulative_pnl)

    def test_lattice_calibration(self):
        tree=calibrated_tree(BASE_CURVE,20,.5,.012)
        state=np.array([1.])
        for n,rates in enumerate(tree):
            d=state*np.exp(-rates*.5)
            state=np.pad(d*.5,(0,1))+np.pad(d*.5,(1,0))
            self.assertAlmostEqual(state.sum(),m.zero_discount(BASE_CURVE,(n+1)*.5),places=12)

    def test_callable_baseline(self):
        b=m.callable_bond()
        self.assertAlmostEqual(b["price"],109.39243680736219,places=9)
        self.assertAlmostEqual(b["noncall_price"],117.70350488273053,places=9)
        self.assertLess(b["price"],b["noncall_price"])
        self.assertGreaterEqual(b["option_value"],0)
        self.assertLess(b["price"],m.callable_bond(bermudan=False)["price"])
        self.assertAlmostEqual(m.callable_bond(bermudan=False)["price"],109.61965027567366,places=9)
        np.testing.assert_array_equal(b["call_dates"],np.arange(5,10,.5))
        self.assertAlmostEqual(m.bond_risk()["dv01"],.059479555625571834,places=10)

    def test_bermudan_schedule_and_risk(self):
        for bp in [-150,0,150]:
            shifted={k:v+bp/10000 for k,v in BASE_CURVE.items()}
            a=m.callable_bond(shifted)
            b=m.callable_bond(shifted,bermudan=False)
            self.assertLessEqual(a["price"],b["price"]+1e-10)
            self.assertLessEqual(b["price"],b["noncall_price"]+1e-10)
        default=m.simulate_callable(days=1)
        single=m.simulate_callable(days=1,bermudan=False)
        self.assertAlmostEqual(default.iloc[0].callable_price,109.39243680736219)
        self.assertNotEqual(default.iloc[0].swap_notional,single.iloc[0].swap_notional)

    def test_swap_pnl(self):
        df=m.simulate_callable(days=5)
        np.testing.assert_allclose(df.daily_pnl.cumsum(),df.hedged_pnl)
        np.testing.assert_allclose(df.bond_pnl.cumsum(),df.unhedged_pnl)
        np.testing.assert_allclose(df.bond_pnl+df.swap_pnl-df.trading_cost,df.daily_pnl)
        self.assertGreater(df.iloc[0].swap_notional,0)

if __name__=="__main__":
    unittest.main()
