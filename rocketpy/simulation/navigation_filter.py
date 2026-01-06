"""Sensor fusion utilities for combining IMU and GNSS measurements.

The :class:`ImuGnssEkf` class implements an extended Kalman filter (EKF)
for the RocketPy six degree-of-freedom (6-DOF) state. It relies on IMU
(accelerometer + gyroscope) readings to propagate the state and fuses GNSS
position fixes to limit drift and improve localization accuracy.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import numpy as np

from rocketpy.mathutils.vector_matrix import Matrix, Vector
from rocketpy.tools import haversine


class ImuGnssEkf:
    """Extended Kalman filter for IMU + GNSS navigation.

    The filter tracks a 6-DOF state composed of position, velocity and
    attitude (unit quaternion). The IMU propagation assumes a strapdown
    inertial model, while GNSS updates are treated as absolute position
    observations in the local East-North-Up (ENU) frame.

    Notes
    -----
    - The position frame is consistent with RocketPy's convention: +X East,
      +Y North, +Z Up.
    - Gravity is added during prediction using the environment value provided
      at initialization. If a different gravity model is desired, it can be
      passed explicitly to :meth:`predict`.
    """

    state_size = 10  # [x, y, z, vx, vy, vz, q0, q1, q2, q3]

    def __init__(
        self,
        environment,
        initial_state: Optional[Sequence[float]] = None,
        initial_covariance: Optional[np.ndarray] = None,
        process_noise: Optional[Sequence[float]] = None,
        accel_noise_density: float = 0.5,
        gyro_noise_density: float = math.radians(0.1),
        gnss_position_std: float = 3.0,
        gnss_altitude_std: float = 5.0,
    ):
        self.base_latitude = environment.latitude
        self.base_longitude = environment.longitude
        self.base_altitude = environment.elevation
        self.earth_radius = environment.earth_radius
        self.gravity_value = -abs(environment.gravity.get_value_opt(environment.elevation))

        self.state = np.zeros(self.state_size)
        if initial_state is not None:
            self.state[:] = np.asarray(initial_state, dtype=float)
        else:
            # Start aligned with inertial frame.
            self.state[6] = 1.0

        if initial_covariance is None:
            self.P = np.eye(self.state_size) * 1.0
        else:
            self.P = np.array(initial_covariance, dtype=float)

        if process_noise is None:
            self.base_process_noise = np.array(
                [
                    0.5,
                    0.5,
                    0.5,
                    0.25,
                    0.25,
                    0.25,
                    math.radians(0.05),
                    math.radians(0.05),
                    math.radians(0.05),
                    math.radians(0.05),
                ]
            )
        else:
            self.base_process_noise = np.asarray(process_noise, dtype=float)

        self.accel_noise_density = accel_noise_density
        self.gyro_noise_density = gyro_noise_density

        self.R_gnss = np.diag(
            [gnss_position_std**2, gnss_position_std**2, gnss_altitude_std**2]
        )

    @staticmethod
    def _normalize_quaternion(quaternion: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(quaternion)
        if norm == 0:
            quaternion[0] = 1.0
            norm = 1.0
        return quaternion / norm

    def _gnss_to_enu(self, latitude: float, longitude: float, altitude: float) -> np.ndarray:
        # Convert latitude/longitude differences to meters using orthogonal great circles.
        north_distance = haversine(
            self.base_latitude, self.base_longitude, latitude, self.base_longitude, self.earth_radius
        )
        if latitude < self.base_latitude:
            north_distance *= -1

        east_distance = haversine(
            self.base_latitude, self.base_longitude, self.base_latitude, longitude, self.earth_radius
        )
        if longitude < self.base_longitude:
            east_distance *= -1

        up_distance = altitude - self.base_altitude
        return np.array([east_distance, north_distance, up_distance], dtype=float)

    def _discrete_process_noise(self, dt: float) -> np.ndarray:
        accel_var = (self.accel_noise_density * dt) ** 2
        gyro_var = (self.gyro_noise_density * dt) ** 2
        q = np.diag(self.base_process_noise)
        q[:3, :3] += np.eye(3) * 0.25 * accel_var * dt**2
        q[3:6, 3:6] += np.eye(3) * accel_var
        q[6:, 6:] += np.eye(4) * gyro_var
        return q

    def predict(
        self,
        accel_body: Iterable[float],
        gyro_body: Iterable[float],
        dt: float,
        gravity: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Propagate the navigation state using IMU measurements."""

        accel_body = np.asarray(accel_body, dtype=float)
        gyro_body = np.asarray(gyro_body, dtype=float)
        gravity_vector = (
            np.asarray(gravity, dtype=float)
            if gravity is not None
            else np.array([0.0, 0.0, self.gravity_value])
        )

        x, y, z, vx, vy, vz, q0, q1, q2, q3 = self.state
        quaternion = np.array([q0, q1, q2, q3], dtype=float)

        # Update quaternion using gyro (body rates in rad/s)
        omega_matrix = np.array(
            [
                [0.0, -gyro_body[0], -gyro_body[1], -gyro_body[2]],
                [gyro_body[0], 0.0, gyro_body[2], -gyro_body[1]],
                [gyro_body[1], -gyro_body[2], 0.0, gyro_body[0]],
                [gyro_body[2], gyro_body[1], -gyro_body[0], 0.0],
            ]
        )
        quaternion = quaternion + 0.5 * omega_matrix @ quaternion * dt
        quaternion = self._normalize_quaternion(quaternion)

        rotation_matrix = Matrix.transformation(quaternion)
        accel_inertial = np.array(rotation_matrix @ Vector(accel_body)) + gravity_vector

        # Integrate acceleration -> velocity -> position
        velocity_update = accel_inertial * dt
        position_update = (np.array([vx, vy, vz]) + 0.5 * velocity_update) * dt

        vx, vy, vz = np.array([vx, vy, vz]) + velocity_update
        x, y, z = np.array([x, y, z]) + position_update

        self.state = np.array([x, y, z, vx, vy, vz, *quaternion])

        # Linearized propagation matrix (position/velocity coupling)
        F = np.eye(self.state_size)
        F[0:3, 3:6] = np.eye(3) * dt

        self.P = F @ self.P @ F.T + self._discrete_process_noise(dt)
        return self.state

    def update_gnss(
        self,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        altitude: Optional[float] = None,
        enu_position: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Fuse a GNSS position measurement (latitude/longitude or ENU)."""

        if enu_position is not None:
            measurement = np.asarray(enu_position, dtype=float)
        elif latitude is not None and longitude is not None and altitude is not None:
            measurement = self._gnss_to_enu(latitude, longitude, altitude)
        else:
            raise ValueError("Either ENU position or latitude/longitude/altitude must be provided.")

        H = np.zeros((3, self.state_size))
        H[:, :3] = np.eye(3)

        innovation = measurement - self.state[:3]
        S = H @ self.P @ H.T + self.R_gnss
        K = self.P @ H.T @ np.linalg.inv(S)

        self.state = self.state + K @ innovation
        self.P = (np.eye(self.state_size) - K @ H) @ self.P
        self.state[6:10] = self._normalize_quaternion(self.state[6:10])
        return self.state

    def step(
        self,
        accel_body: Iterable[float],
        gyro_body: Iterable[float],
        dt: float,
        gnss_measurement: Optional[Sequence[float]] = None,
        measurement_is_enu: bool = False,
    ) -> np.ndarray:
        """Perform a predict-update cycle using IMU (mandatory) and GNSS (optional)."""

        self.predict(accel_body=accel_body, gyro_body=gyro_body, dt=dt)
        if gnss_measurement is not None:
            if measurement_is_enu:
                self.update_gnss(enu_position=gnss_measurement)
            else:
                lat, lon, alt = gnss_measurement
                self.update_gnss(latitude=lat, longitude=lon, altitude=alt)
        return self.state
