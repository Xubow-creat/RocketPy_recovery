import numpy as np

from rocketpy.simulation import ImuGnssEkf


def test_predict_keeps_state_without_input(example_spaceport_env):
    ekf = ImuGnssEkf(
        example_spaceport_env,
        accel_noise_density=0.0,
        gyro_noise_density=0.0,
    )
    initial_state = ekf.state.copy()

    ekf.predict([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], dt=0.1, gravity=[0.0, 0.0, 0.0])

    assert np.allclose(ekf.state[:6], initial_state[:6])
    assert np.isclose(np.linalg.norm(ekf.state[6:10]), 1.0)


def test_gnss_update_moves_toward_measurement(example_spaceport_env):
    ekf = ImuGnssEkf(
        example_spaceport_env,
        gnss_position_std=0.5,
        gnss_altitude_std=0.5,
    )
    measurement = np.array([10.0, -5.0, 2.0])
    distance_before = np.linalg.norm(measurement - ekf.state[:3])

    ekf.update_gnss(enu_position=measurement)

    distance_after = np.linalg.norm(measurement - ekf.state[:3])
    assert distance_after < distance_before
    assert np.isclose(np.linalg.norm(ekf.state[6:10]), 1.0)
