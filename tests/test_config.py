import math
from pathlib import Path

import pytest

from axisym_heat_fem.config import ConfigError, load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"


def test_load_physical_config() -> None:
    config = load_config(CONFIG_PATH)

    assert config.geometry.radius == pytest.approx(0.10)
    assert config.geometry.height == pytest.approx(0.15)
    assert config.initial_temperature == pytest.approx(20.0)
    assert config.source_value == 0.0
    assert config.max_speed == pytest.approx(0.01)
    assert config.quadrature_order == 6
    assert config.stabilization == "supg"
    assert config.linear_solver.method == "direct"
    assert config.boundary.wall.heat_transfer_coefficient == 10.0
    assert config.boundary.top.ambient_temperature == 20.0
    assert config.output.directory == Path("results/physical")
    assert config.output.save_interval == 60.0


def test_derived_parameters() -> None:
    config = load_config(CONFIG_PATH)

    assert config.geometry.bottom_area == pytest.approx(math.pi * 0.01)
    assert config.geometry.volume == pytest.approx(math.pi * 0.0015)
    assert config.material.volumetric_heat_capacity == pytest.approx(4174472.4)
    assert config.material.thermal_diffusivity == pytest.approx(0.6 / 4174472.4)
    assert config.heating_flux == pytest.approx(100.0 / (math.pi * 0.01))
    assert config.mass == pytest.approx(998.2 * math.pi * 0.0015)
    assert config.mesh.node_count == 651
    assert config.mesh.element_count == 1200
    assert config.time.steps == 600


@pytest.mark.parametrize(
    ("old", "new", "expected_key"),
    [
        ("radius = 0.10", "radius = 0.0", "geometry.radius"),
        ("height = 0.15", "height = -0.15", "geometry.height"),
        ("density = 998.2", "density = nan", "material.density"),
        ("specific_heat = 4182.0", "specific_heat = true", "material.specific_heat"),
        ("thermal_conductivity = 0.6", "thermal_conductivity = 0.0", "thermal_conductivity"),
        ("radial_divisions = 20", "radial_divisions = 20.5", "mesh.radial_divisions"),
        ("heating_power = 100.0", "heating_power = -1.0", "boundary.bottom.heating_power"),
        ('type = "symmetry"', 'type = "dirichlet"', "boundary.axis.type"),
        ("max_speed = 0.01", "max_speed = -0.01", "velocity.max_speed"),
        ("step = 1.0", "step = 0.0", "time.step"),
        ("step = 1.0", "step = 7.0", "time interval"),
        ("end = 600.0", "end = 0.0", "time.end"),
        ('method = "supg"', 'method = "unknown"', "stabilization.method"),
        ("quadrature_order = 6", "quadrature_order = 1", "fem.quadrature_order"),
        ("radius = 0.10", "", "geometry.radius"),
    ],
)
def test_invalid_config(tmp_path: Path, old: str, new: str, expected_key: str) -> None:
    text = CONFIG_PATH.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "invalid.toml"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")

    with pytest.raises(ConfigError) as exc_info:
        load_config(path)

    assert expected_key in str(exc_info.value)


def test_zero_velocity_and_no_stabilization(tmp_path: Path) -> None:
    text = CONFIG_PATH.read_text(encoding="utf-8")
    text = text.replace("max_speed = 0.01", "max_speed = 0.0")
    text = text.replace('method = "supg"', 'method = "none"')
    path = tmp_path / "stationary.toml"
    path.write_text(text, encoding="utf-8")

    config = load_config(path)

    assert config.max_speed == 0.0
    assert config.stabilization == "none"


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Cannot read configuration"):
        load_config(tmp_path / "missing.toml")


def test_invalid_toml(tmp_path: Path) -> None:
    path = tmp_path / "broken.toml"
    path.write_text("[geometry\nradius = 0.1", encoding="utf-8")

    with pytest.raises(ConfigError, match="Cannot read configuration"):
        load_config(path)
