"""Tests for config loading and validation."""

from pathlib import Path

import pytest
import yaml

from flexpilot.config import DEFAULT_CONFIG_PATH, ConfigError, load_config


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg.location.name == "Gärtringen"
    assert cfg.battery.capacity_kwh == 10
    assert cfg.battery.soc_min < cfg.battery.soc_max
    assert cfg.ev.enabled is False and cfg.heat_pump.enabled is False
    assert cfg.seed == 42
    assert cfg.grid_fee.fee_for_hour(17, 1) == cfg.grid_fee.high.eur_per_kwh
    assert cfg.grid_fee.fee_for_hour(17, 7) == cfg.grid_fee.high.eur_per_kwh  # Q3: Modul 3 active (all quarters)
    assert cfg.grid_fee.active_quarters == (1, 2, 3, 4) and cfg.tariff_version == "netzebw_2026_v2"


def test_soc_min_not_below_soc_max_raises(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["battery"]["soc_min"] = 0.95
    raw["battery"]["soc_max"] = 0.10
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="soc_min"):
        load_config(bad)


def test_env_settings_loaded() -> None:
    cfg = load_config()
    assert cfg.no_feed_in_at_negative_price is True
    assert cfg.wear_cost_eur_per_kwh == 0.02
    assert cfg.forecast_noise == 0.10


def test_invalid_active_quarters_raise(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["grid_fee"]["active_quarters"] = [1, 5]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match="active_quarters"):
        load_config(bad)


def _write(tmp_path: Path, raw: dict) -> Path:  # type: ignore[type-arg]
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return path


def test_tiers_must_cover_every_hour_exactly_once(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["grid_fee"]["tiers"]["NT"]["hours"] = [[10, 15]]  # hour 14 now in NT and ST
    with pytest.raises(ConfigError, match="exactly once"):
        load_config(_write(tmp_path, raw))


def test_tiers_and_tariff_version_are_required(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    del raw["tariff_version"]
    with pytest.raises(ConfigError, match="tariff_version"):
        load_config(_write(tmp_path, raw))
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["grid_fee"]["tiers"]["HT"]["hours"] = [[17, 25]]
    with pytest.raises(ConfigError, match="HT"):
        load_config(_write(tmp_path, raw))
