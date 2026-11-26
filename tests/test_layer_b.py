"""Tests for Layer B (EV): Layer A regression, EV schedule, charging physics, shortfall penalty, LP, wrappers."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from flexpilot.baselines.ev_rules import EV_RULES, EVImmediatePolicy
from flexpilot.baselines.lp_optimum import LPOptimumPolicy, solve_env_day
from flexpilot.baselines.rules import SelfConsumptionPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import PROCESSED_PATH, load_hourly
from flexpilot.env import FlattenEVAction, FlexHomeEnv
from flexpilot.env.ev_schedule import EVDay, ev_day
from flexpilot.env.flex_home_env import OBS_SIZE, OBS_SIZE_B, EVMode, Mode
from flexpilot.eval.evaluate import day_metrics, evaluate, run_episode

LAYER_B = PROJECT_ROOT / "configs" / "household_layer_b.yaml"
AUTO, HOLD = int(Mode.AUTO), int(Mode.HOLD)
OFF, PV_ONLY, FAST = int(EVMode.OFF), int(EVMode.PV_ONLY), int(EVMode.FAST)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


@pytest.fixture(scope="module")
def cfg_a() -> HouseholdConfig:
    return load_config()


@pytest.fixture(scope="module")
def cfg_b() -> HouseholdConfig:
    return load_config(LAYER_B)


def env_b(sample: pd.DataFrame, cfg: HouseholdConfig) -> FlexHomeEnv:
    return FlexHomeEnv(data=sample, split="train", config=cfg)


# ---------------------------------------------------------------------------------------
# Layer A must stay bit-identical (golden values measured before Layer B existed)
# ---------------------------------------------------------------------------------------
def test_layer_a_is_bit_identical_on_sample(sample: pd.DataFrame, cfg_a: HouseholdConfig) -> None:
    env = FlexHomeEnv(data=sample, split="train", config=cfg_a)
    assert not env.ev_enabled and env.observation_space.shape == (OBS_SIZE,) and env.action_space.n == 5
    sc = evaluate(SelfConsumptionPolicy(cfg_a), env=env)["net_cost_eur"].to_numpy()
    lp = evaluate("lp", env=env)["net_cost_eur"].to_numpy()
    assert float(sc.sum()) == pytest.approx(21.104119573356844, abs=1e-12)
    assert float(lp.sum()) == pytest.approx(17.212430599818678, abs=1e-12)
    env = FlexHomeEnv(data=sample, split="train", config=cfg_a)
    obs, _ = env.reset(seed=123)
    total, obs_sum, rng = 0.0, float(obs.sum()), np.random.default_rng(5)
    for _ in range(3):
        done = False
        while not done:
            obs, r, terminated, truncated, _ = env.step(int(rng.integers(5)))
            total, obs_sum, done = total + r, obs_sum + float(obs.sum()), terminated or truncated
        obs, _ = env.reset()
        obs_sum += float(obs.sum())
    assert total == pytest.approx(-6.31178982725031, abs=1e-12)
    assert obs_sum == pytest.approx(1410.1107664108276, abs=1e-9)


@pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="full processed data not available")
def test_layer_a_val_reference_numbers(cfg_a: HouseholdConfig) -> None:
    env = FlexHomeEnv(split="val", config=cfg_a)
    assert evaluate(SelfConsumptionPolicy(cfg_a), env=env)["net_cost_eur"].mean() == pytest.approx(0.4538, abs=5e-5)
    assert evaluate("lp", env=env)["net_cost_eur"].mean() == pytest.approx(0.2765, abs=5e-5)


def test_layer_a_obs_is_prefix_of_layer_b_obs(
    sample: pd.DataFrame, cfg_a: HouseholdConfig, cfg_b: HouseholdConfig
) -> None:
    opts = {"date": "2024-01-03", "soc": 0.5}
    obs_a, _ = FlexHomeEnv(data=sample, split="train", config=cfg_a).reset(seed=1, options=opts)
    obs_b, _ = FlexHomeEnv(data=sample, split="train", config=cfg_b).reset(seed=1, options={**opts, "ev_soc": 0.5})
    assert obs_b.shape == (OBS_SIZE_B,) and np.array_equal(obs_a, obs_b[:OBS_SIZE])
    assert obs_b[OBS_SIZE] == pytest.approx(0.5)  # EV SoC first of the appended block


def test_config_layer_b_inherits_default(cfg_a: HouseholdConfig, cfg_b: HouseholdConfig) -> None:
    assert not cfg_a.ev.enabled and cfg_b.ev.enabled
    assert cfg_a.battery == cfg_b.battery and cfg_b.ev.max_power_kw == 11 and cfg_b.ev.target_soc == 0.8


def test_check_env_layer_a_b_and_flattened(
    sample: pd.DataFrame, cfg_a: HouseholdConfig, cfg_b: HouseholdConfig
) -> None:
    check_env(FlexHomeEnv(data=sample, split="train", config=cfg_a), skip_render_check=True)
    check_env(env_b(sample, cfg_b), skip_render_check=True)
    check_env(FlattenEVAction(env_b(sample, cfg_b)).unwrapped, skip_render_check=True)


# ---------------------------------------------------------------------------------------
# EV schedule
# ---------------------------------------------------------------------------------------
def test_ev_schedule_is_deterministic_and_in_range(cfg_b: HouseholdConfig) -> None:
    sch, trips = cfg_b.ev.schedule, []
    for offset in range(120):
        day = dt.date(2025, 1, 1) + dt.timedelta(days=offset)
        a, b = ev_day(day, sch), ev_day(day, sch)
        assert a == b
        if day.weekday() < 5:
            assert a.has_trip and 6 <= a.departure_hour <= 8 and 17 <= a.arrival_hour <= 19  # type: ignore[operator]
        elif a.has_trip:
            assert 10 <= a.departure_hour <= 12 and 15 <= a.arrival_hour <= 17  # type: ignore[operator]
        if a.has_trip:
            assert 3.0 <= a.trip_kwh <= 15.0
            trips.append(day.weekday() >= 5)
    weekend_days = sum(1 for o in range(120) if (dt.date(2025, 1, 1) + dt.timedelta(days=o)).weekday() >= 5)
    assert 0.3 < sum(trips) / weekend_days < 0.7  # about half of the weekend days have a trip


def test_ev_day_home_hours() -> None:
    day = EVDay(dt.date(2025, 1, 1), 7, 17, 6.0)
    assert [h for h in range(24) if not day.at_home(h)] == list(range(7, 17))
    assert all(EVDay(dt.date(2025, 1, 1), None, None, 0.0).at_home(h) for h in range(24))


# ---------------------------------------------------------------------------------------
# Charging physics and reward
# ---------------------------------------------------------------------------------------
def test_ev_cannot_charge_when_away_and_fast_respects_limits(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    env = env_b(sample, cfg_b)
    env.reset(seed=0, options={"date": "2024-01-03", "soc": 0.5, "ev_soc": 0.5})
    env._ev_day = EVDay(env.date, 7, 17, 5.0)
    for _ in range(24):
        _, _, _, _, info = env.step([HOLD, FAST])
        assert info["ev_charge_kwh"] <= cfg_b.ev.max_power_kw + 1e-9
        assert info["ev_soc"] <= cfg_b.ev.soc_max + 1e-12
        if not info["ev_at_home"]:
            assert info["ev_charge_kwh"] == 0.0
    hist = env.episode_history()
    assert (hist.loc[(hist["hour"] >= 7) & (hist["hour"] < 17), "ev_charge_kwh"] == 0).all()
    assert hist["ev_charge_kwh"].iloc[0] == pytest.approx(11.0) and hist["ev_charge_kwh"].iloc[:6].sum() > 0


def test_pv_only_never_imports_from_the_grid(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    probe = env_b(sample, cfg_b)

    def surplus(date: dt.date) -> float:
        probe.reset(seed=0, options={"date": date.isoformat(), "soc": 0.5, "ev_soc": 0.2})
        d = probe.day_inputs()
        return float((d["pv_kw"] - d["load_kw"]).clip(lower=0).sum())

    best_day = max(probe.days, key=surplus)  # the sample day with the most PV surplus (January: little)

    def play(ev_mode: int) -> pd.DataFrame:
        env = env_b(sample, cfg_b)
        env.reset(seed=0, options={"date": best_day.isoformat(), "soc": 0.5, "ev_soc": 0.2})
        env._ev_day = EVDay(env.date, None, None, 0.0)  # home all day
        for _ in range(24):
            env.step([HOLD, ev_mode])  # idle battery: the PV surplus is left for the EV
        return env.episode_history()

    off, pv = play(OFF), play(PV_ONLY)
    assert pv["ev_charge_kwh"].sum() > 0  # the sample day has PV surplus
    assert (pv["ev_charge_grid_kwh"].abs() < 1e-9).all()
    assert np.allclose(pv["import_kwh"], off["import_kwh"])  # the EV added no grid import


def test_shortfall_penalty_on_hand_made_day(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    env = env_b(sample, cfg_b)
    env.reset(seed=0, options={"date": "2024-01-03", "soc": 0.5, "ev_soc": 0.3})
    env._ev_day = EVDay(env.date, 7, 17, 5.0)
    infos = [env.step([HOLD, OFF])[4] for _ in range(24)]
    shortfall_kwh = (0.8 - 0.3) * 60.0  # 30 kWh missing at 07:00
    first = infos[6]  # booked in the last home hour before the departure
    assert first["ev_departures"] == 1 and first["ev_shortfall_kwh"] == pytest.approx(shortfall_kwh)
    assert first["ev_shortfall_eur"] == pytest.approx(shortfall_kwh * 0.79)
    assert first["reward"] == pytest.approx(-first["cost_eur"] - first["wear_eur"] - shortfall_kwh * 0.79)
    assert sum(i["ev_shortfall_kwh"] for i in infos) == pytest.approx(shortfall_kwh)
    assert infos[16]["ev_trip_kwh"] == pytest.approx(5.0)  # subtracted on arrival
    assert infos[-1]["ev_soc"] == pytest.approx(0.3 - 5.0 / 60.0)
    # EV energy lost during the day (deficit) is valued at the day's mean price / efficiency 0.9 on the grid side
    day_buy = env.day_inputs()["buy_price"].to_numpy()
    assert infos[-1]["ev_terminal_correction_eur"] == pytest.approx(-(5.0 / 0.9) * day_buy.mean())


def test_flatten_wrapper_round_trips_all_15_actions(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    env = FlattenEVAction(env_b(sample, cfg_b))
    assert env.action_space.n == 15
    seen = set()
    for a in range(15):
        pair = env.action(a)
        assert 0 <= pair[0] < 5 and 0 <= pair[1] < 3
        assert env.reverse_action(pair) == a
        seen.add(tuple(pair))
    assert len(seen) == 15
    env.reset(seed=0)
    _, _, _, _, info = env.step(7)  # battery 2 (SAVE_PV), EV 1 (PV_ONLY)
    assert info["action"] == 2 and info["ev_action"] == 1


# ---------------------------------------------------------------------------------------
# LP and rules
# ---------------------------------------------------------------------------------------
def test_lp_has_no_shortfall_and_matches_env_replay(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    env = env_b(sample, cfg_b)
    for date in env.days[:3]:
        env.reset(seed=0, options={"date": date.isoformat(), "soc": 0.5, "ev_soc": env.nominal_ev_soc(date)})
        lp = solve_env_day(env)
        hist = run_episode(env, LPOptimumPolicy(cfg_b), date.isoformat(), 0.5)
        row = day_metrics(hist, cfg_b.battery.capacity_kwh)
        assert row["ev_shortfall_kwh"] == pytest.approx(0.0, abs=1e-6)
        assert row["net_cost_eur"] == pytest.approx(lp.objective_eur, abs=1e-6)  # LP economics == env economics


def test_rules_reach_the_target_and_order_by_cost(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    env = env_b(sample, cfg_b)
    costs = {}
    for name, cls in EV_RULES.items():
        days = evaluate(cls(cfg_b), env=env, n_days=6)
        assert days["ev_shortfall_kwh"].sum() == pytest.approx(0.0, abs=1e-6), name
        costs[name] = days["net_cost_eur"].mean()
    lp = evaluate(LPOptimumPolicy(cfg_b), env=env, n_days=6)["net_cost_eur"].mean()
    assert lp <= min(costs.values()) + 1e-6  # LP is an upper bound for every rule
    assert costs["EV_SmartCheapest"] < costs["EV_Immediate"]
    assert isinstance(EVImmediatePolicy(cfg_b).act(None, env), np.ndarray)


def test_viewer_layer_b_policies_and_ev_card(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    from flexpilot.app_support import LiveEpisode, discover_policies

    specs = discover_policies(layer="B")
    assert list(specs)[1:4] == ["EV_Immediate", "EV_PVFirst", "EV_SmartCheapest"] and "LP optimum" in specs
    env = env_b(sample, cfg_b)
    for label, spec in specs.items():  # every Layer B viewer policy plays a full day (incl. the continuous LP)
        ep = LiveEpisode(env, spec.factory(cfg_b), env.days[1], 0.5, 0)
        while ep.step() is not None:
            pass
        assert ep.hours_played == 24 and "ev_charge_kwh" in ep.rows[-1], label


# ---------------------------------------------------------------------------------------
# Consistent EV start state and the LP without battery grid charging
# ---------------------------------------------------------------------------------------
def test_ev_start_soc_follows_the_formula(
    monkeypatch: pytest.MonkeyPatch, sample: pd.DataFrame, cfg_b: HouseholdConfig
) -> None:
    import flexpilot.env.ev_schedule as sched

    day = dt.date(2025, 3, 4)
    for trip, expected in ((12.0, 0.8 - 12.0 / 60.0), (45.0, 0.1), (None, 0.8)):  # clipped at 0.1 / no trip -> target
        fake = EVDay(day, 7, 17, trip) if trip is not None else EVDay(day, None, None, 0.0)
        monkeypatch.setattr(sched, "ev_day", lambda d, s, fake=fake: fake)
        assert sched.nominal_ev_start_soc(day, cfg_b.ev) == pytest.approx(expected)
    monkeypatch.undo()
    # real schedule: yesterday's trip decides
    prev = ev_day(day - dt.timedelta(days=1), cfg_b.ev.schedule)
    want = np.clip(0.8 - prev.trip_kwh / 60.0, 0.1, 1.0) if prev.has_trip else 0.8
    assert sched.nominal_ev_start_soc(day, cfg_b.ev) == pytest.approx(want)


def test_eval_uses_nominal_start_and_training_adds_bounded_noise(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    env = env_b(sample, cfg_b)
    date = env.days[3]
    nominal = env.nominal_ev_soc(date)
    hist = run_episode(env, EVImmediatePolicy(cfg_b), date.isoformat(), 0.5)
    first = hist.iloc[0]
    assert first["ev_soc"] - 0.9 * first["ev_charge_kwh"] / 60.0 == pytest.approx(nominal)  # started at the nominal SoC
    starts = []
    for seed in range(20):
        env.reset(seed=seed, options={"date": date.isoformat()})
        starts.append(env.ev_start_soc)
    assert all(abs(x - nominal) <= cfg_b.ev.start_soc_noise + 1e-12 for x in starts) and np.std(starts) > 0.01
    assert all(0.1 <= x <= 1.0 for x in starts)


def test_ev_charges_about_the_trip_energy_on_the_sample(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    from flexpilot.baselines.ev_rules import EVSmartCheapestPolicy

    env = env_b(sample, cfg_b)
    days = evaluate(EVSmartCheapestPolicy(cfg_b), env=env)
    stored, trip = 0.9 * days["ev_charge_kwh"].mean(), days["ev_trip_kwh"].mean()
    # Loose: the 3 charging modes always charge whole hours (up to ~10 kWh), so some overshoot is unavoidable, but it
    # must not be the old inconsistency (fixed 0.5 start: charge ~ 2.5x the trips).
    assert 0.8 * trip <= stored <= 1.8 * trip


def test_lp_without_battery_grid_charge_never_grid_charges(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    from flexpilot.eval.evaluate import evaluate_with_hours, grid_charge_stats

    env = env_b(sample, cfg_b)
    dates = env.days[:5]
    days, hours = evaluate_with_hours(LPOptimumPolicy(cfg_b, battery_grid_charge=False), env, dates=dates)
    assert grid_charge_stats(hours, cfg_b)["grid_charge_kwh_day"] == pytest.approx(0.0, abs=1e-6)
    free, _ = evaluate_with_hours(LPOptimumPolicy(cfg_b), env, dates=dates)
    assert free["net_cost_eur"].mean() <= days["net_cost_eur"].mean() + 1e-6  # the constraint can only cost money


# ---------------------------------------------------------------------------------------
# EV_SmartPV
# ---------------------------------------------------------------------------------------
class _StubEnv:
    """Minimal env interface for the rules: hand-made prices, EV state and PV."""

    def __init__(
        self, t: int, prices: list[float], departure: int | None, needed_kwh: float, pv_surplus_kw: float = 0.0
    ):
        from types import SimpleNamespace

        self.t = t
        self._prices, self._dep, self._needed, self._surplus = prices, departure, needed_kwh, pv_surplus_kw
        self.battery = SimpleNamespace(soc=0.95, soc_max=0.95, capacity_kwh=10.0, eta=0.95**0.5, max_power_kw=5.0)

    def ev_state(self) -> dict:  # type: ignore[type-arg]
        return {"soc": 0.5, "at_home": True, "departure_hour": self._dep, "needed_kwh": self._needed}

    def day_inputs(self) -> pd.DataFrame:
        return pd.DataFrame({"buy_price": self._prices})

    def current_inputs(self) -> dict[str, float]:
        return {"pv_kw": self._surplus + 0.3, "load_kw": 0.3}


def test_smart_pv_picks_the_k_cheapest_hours(cfg_b: HouseholdConfig) -> None:
    from flexpilot.baselines.ev_rules import EVSmartPVDayPlanPolicy, EVSmartPVPolicy

    prices = [0.30, 0.25, 0.10, 0.12, 0.40, 0.11, 0.35, 0.50] + [0.3] * 16
    # needs 20 kWh stored = ceil(20 / 9.9) = 3 FAST hours before the departure at 08:00 -> cheapest: hours 2, 3, 5
    # (re-planned every hour: each FAST hour stores 9.9 kWh and lowers the remaining need)
    chosen, needed = [], 20.0
    for t in range(8):
        if EVSmartPVPolicy(cfg_b).ev_mode(_StubEnv(t, prices, 8, needed)) == EVMode.FAST:  # type: ignore[arg-type]
            chosen.append(t)
            needed = max(0.0, needed - 9.9)
    assert chosen == [2, 3, 5]
    # no departure left today: the evening plan (EV_SmartPV) charges in the cheapest remaining hours, the day plan not
    evening_prices, evening, needed = [0.3] * 18 + [0.5, 0.2, 0.3, 0.4, 0.45, 0.6], [], 5.0
    for t in range(18, 24):
        if EVSmartPVPolicy(cfg_b).ev_mode(_StubEnv(t, evening_prices, None, needed)) == EVMode.FAST:  # type: ignore[arg-type]
            evening.append(t)
            needed = 0.0
    assert evening == [19]
    stub = _StubEnv(19, [0.3] * 18 + [0.5, 0.2, 0.3, 0.4, 0.45, 0.6], None, 5.0)
    assert EVSmartPVDayPlanPolicy(cfg_b).ev_mode(stub) == EVMode.OFF  # type: ignore[arg-type]
    # nothing needed -> OFF
    assert EVSmartPVPolicy(cfg_b).ev_mode(_StubEnv(2, prices, 8, 0.0)) == EVMode.OFF  # type: ignore[arg-type]


def test_smart_pv_uses_pv_only_when_surplus_is_large_enough(cfg_b: HouseholdConfig) -> None:
    from flexpilot.baselines.ev_rules import EVSmartPVPolicy

    prices = [0.3] * 24
    rule = EVSmartPVPolicy(cfg_b)  # battery full in the stub: it takes none of the surplus
    assert rule.ev_mode(_StubEnv(12, prices, None, 0.0, pv_surplus_kw=1.5)) == EVMode.PV_ONLY  # type: ignore[arg-type]
    assert rule.ev_mode(_StubEnv(12, prices, None, 0.0, pv_surplus_kw=1.3)) == EVMode.OFF  # type: ignore[arg-type]
    # the battery takes the surplus first (empty battery): not enough is left for the EV
    empty = _StubEnv(12, prices, None, 0.0, pv_surplus_kw=1.5)
    empty.battery.soc = 0.2
    assert rule.ev_mode(empty) == EVMode.OFF  # type: ignore[arg-type]


def test_smart_pv_never_misses_the_target_on_the_sample(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    from flexpilot.baselines.ev_rules import EVSmartPVDayPlanPolicy, EVSmartPVPolicy

    env = env_b(sample, cfg_b)
    for cls in (EVSmartPVPolicy, EVSmartPVDayPlanPolicy):
        days = evaluate(cls(cfg_b), env=env)
        assert days["ev_shortfall_kwh"].sum() == pytest.approx(0.0, abs=1e-6), cls.__name__


def test_viewer_ev_helpers_and_flow_arrows_add_up(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    from flexpilot.agents.shield import EVSafetyShield
    from flexpilot.app_figures import ev_kpi, ev_view, flow_figure, live_charts
    from flexpilot.app_support import LiveEpisode
    from flexpilot.env.flows import energy_flows

    env = env_b(sample, cfg_b)
    ep = LiveEpisode(env, EVSafetyShield(EVImmediatePolicy(cfg_b), cfg_b), env.days[1], 0.5, 0)
    env._ev_day = EVDay(env.date, 7, 17, 5.0)
    while ep.step() is not None:
        pass
    rows = ep.rows
    start = env.ev_start_soc
    home = ev_view(rows[3], cfg_b.ev, env.ev_schedule, start)
    assert home["at_home"] and home["departs"] == 7 and ev_kpi(home)[1].endswith("departs 07:00")
    away = ev_view(rows[10], cfg_b.ev, env.ev_schedule, start)
    assert not away["at_home"] and away["returns"] == 17 and "away, back ~17:00" in ev_kpi(away)[1]
    for row in rows:  # grid import = house + battery charge + EV from the grid
        fl = energy_flows(row["pv_kw"], row["load_kw"], row["battery_grid_kwh"])
        assert row["import_kwh"] == pytest.approx(
            fl["grid_house"] + fl["grid_battery"] + row["ev_charge_grid_kwh"], abs=1e-9
        )
    charging = next(r for r in rows if r["ev_charge_grid_kwh"] > 0.1)
    fig = flow_figure(
        charging, charging["soc"], 0.1, 0.95, "x", 5.0, ev=ev_view(charging, cfg_b.ev, env.ev_schedule, start)
    )
    texts = [a.text for a in fig.layout.annotations]
    assert any("🚗" in t for t in texts) and f"<b>{charging['ev_charge_grid_kwh']:.2f} kWh</b>" in texts
    assert not any("incl. EV" in t for t in texts)
    away_fig = flow_figure(rows[10], rows[10]["soc"], 0.1, 0.95, "x", 5.0, ev=away)
    assert any("away (back ~17:00)" in a.text for a in away_fig.layout.annotations)
    assert not any(
        "🚗" in a.text for a in flow_figure(rows[10], 0.5, 0.1, 0.95).layout.annotations
    )  # Layer A: no EV node
    shield_row = dict(rows[3], shield_override=True)
    assert any(
        "shield" in a.text
        for a in flow_figure(
            shield_row, 0.5, 0.1, 0.95, ev=ev_view(shield_row, cfg_b.ev, env.ev_schedule, start)
        ).layout.annotations
    )
    profile = env.day_inputs().assign(
        window="standard", buy_price=0.3, day_ahead_eur_kwh=0.1, feed_in_eur_per_kwh=0.08, feed_in_price=0.08
    )
    charts = live_charts(profile, ep.history(), ep.history(), "a", "b", 0.1, 0.95,
                         ev={"target_soc": 0.8, "departure_hour": 7, "arrival_hour": 17})  # fmt: skip
    assert any(t.name == "EV charging" for t in charts.data) and any("EV" in (t.name or "") for t in charts.data)
