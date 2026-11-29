"""
Synthetic data generation for multi-point source reconstruction experiments.
"""

import numpy as np
import torch

from common.forward_model import compute_detector_response_torch
from common.geometry import (
    derive_search_volume_from_trajectory_cylinder,
    EPS,
    make_detector_geometry,
    make_detector_trajectory,
)


# Photons of the 140 keV line emitted per Tc-99m decay.
TC99M_PHOTON_YIELD = 0.885


def activity_mbq_to_photons_per_second(activity_mbq, photon_yield=TC99M_PHOTON_YIELD):
    """Convert source activity [MBq] to emitted photons per second (into 4 pi)."""
    return float(activity_mbq) * 1e6 * float(photon_yield)


def photons_per_second_to_activity_mbq(photons_per_second, photon_yield=TC99M_PHOTON_YIELD):
    """Convert emitted photons per second back to source activity [MBq]."""
    return float(photons_per_second) / (1e6 * float(photon_yield))


def gaussian_source_components(
    position,
    strength,
    spread_cm,
    component_spacing_cm=0.25,
    edge_relative_activity=0.25,
):
    """
    Approximate a diffuse 3D Gaussian source by a dense deterministic cloud.

    The returned components are the source used by the forward model. They are
    sampled on a fixed spatial grid, so smaller spread_cm makes a smaller blob
    instead of packing the same number of points into a smaller volume.
    spread_cm is treated as the visible blob radius: edge_relative_activity
    controls how much activity remains at that radius compared with the center.
    Their strengths sum to the requested total strength. spread_cm == 0 keeps a
    point source.
    """
    position = np.asarray(position, dtype=float)
    strength = float(strength)
    spread_cm = float(spread_cm)
    component_spacing_cm = float(component_spacing_cm)
    if component_spacing_cm <= EPS:
        raise ValueError("component_spacing_cm must be > 0.")
    edge_relative_activity = float(edge_relative_activity)
    if not 0.0 < edge_relative_activity < 1.0:
        raise ValueError("edge_relative_activity must be between 0 and 1.")
    if spread_cm <= EPS:
        return [
            {
                "position": position.copy(),
                "strength": strength,
                "weight": 1.0,
            }
        ]

    radius_cm = spread_cm
    sigma_cm = radius_cm / np.sqrt(-2.0 * np.log(edge_relative_activity))
    max_offset_steps = int(np.ceil(radius_cm / component_spacing_cm))
    axis_offsets = (
        np.arange(-max_offset_steps, max_offset_steps + 1, dtype=float)
        * component_spacing_cm
    )
    axis_offsets = axis_offsets[np.abs(axis_offsets) <= radius_cm + EPS]

    offsets = []
    weights = []
    for x_offset in axis_offsets:
        for y_offset in axis_offsets:
            for z_offset in axis_offsets:
                offset = np.array([x_offset, y_offset, z_offset], dtype=float)
                radius_squared = float(np.dot(offset, offset))
                if radius_squared > radius_cm**2:
                    continue
                normalized_radius_squared = radius_squared / max(sigma_cm**2, EPS)
                offsets.append(offset)
                weights.append(float(np.exp(-0.5 * normalized_radius_squared)))

    weights = np.asarray(weights, dtype=float)
    weights /= max(float(np.sum(weights)), EPS)
    return [
        {
            "position": position + offset,
            "strength": strength * weight,
            "weight": weight,
        }
        for offset, weight in zip(offsets, weights)
    ]


def expected_counts_multi_source(
    sources,
    geometry,
    rotations,
    translations,
    channel_scales,
    backgrounds,
    distance_power,
    angular_peak_angle_deg=0.0,
    angular_width_deg=None,
    collimator_half_angle_deg=None,
    collimator_edge_width_deg=3.0,
    collimator_leakage=0.0,
    skin_thickness_cm=0.0,
    skin_mu_per_cm=0.0,
    detector_intrinsic_efficiency=1.0,
):
    """Forward model for several possibly extended sources, evaluated on GPU."""
    mean_counts = np.broadcast_to(backgrounds, (len(translations), len(backgrounds))).copy()

    all_positions = []
    all_strengths = []

    for source in sources:
        components = source.get("components")
        if components is None:
            components = gaussian_source_components(
                position=source["position"],
                strength=source["strength"],
                spread_cm=source.get("spread_cm", 0.0),
            )

        for component in components:
            all_positions.append(component["position"])
            all_strengths.append(component["strength"])

    if not all_positions:
        return mean_counts

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_positions = np.array(all_positions, dtype=float)
    all_strengths_tensor = torch.as_tensor(all_strengths, dtype=torch.float32, device=device)

    chunk_size = 4096
    num_components = len(all_positions)

    for start in range(0, num_components, chunk_size):
        stop = min(start + chunk_size, num_components)
        pos_chunk = all_positions[start:stop]
        strengths_chunk = all_strengths_tensor[start:stop]

        response_chunk = compute_detector_response_torch(
            source_position=pos_chunk,
            geometry=geometry,
            rotations=rotations,
            translations=translations,
            channel_scales=channel_scales,
            distance_power=distance_power,
            angular_peak_angle_deg=angular_peak_angle_deg,
            angular_width_deg=angular_width_deg,
            collimator_half_angle_deg=collimator_half_angle_deg,
            collimator_edge_width_deg=collimator_edge_width_deg,
            collimator_leakage=collimator_leakage,
            skin_thickness_cm=skin_thickness_cm,
            skin_mu_per_cm=skin_mu_per_cm,
            detector_intrinsic_efficiency=detector_intrinsic_efficiency,
            device=device,
            dtype=torch.float32,
        )

        chunk_contribution = torch.sum(response_chunk * strengths_chunk[:, None, None], dim=0)
        mean_counts += chunk_contribution.detach().cpu().numpy()

    return mean_counts


def generate_synthetic_dataset(
    num_measurements,
    seed,
    orientation_mode,
    fixed_view_direction,
    source_specs,
    num_channels,
    diode_pitch,
    background_mean_per_second,
    background_channel_std_per_second,
    channel_scale_mean,
    channel_scale_std,
    generation_distance_power,
    measurement_duration_seconds,
    trajectory_center,
    search_radius,
    cylinder_height,
    trajectory_mode,
    angular_jitter_deg,
    lateral_span,
    vertical_span,
    base_distance,
    distance_span,
    orbit_radius,
    orbit_radius_span,
    orbit_angle_span_deg,
    orbit_start_angle_deg,
    orbit_vertical_span,
    fixed_sweep_z_range_deg,
    fixed_sweep_x_range_deg,
    generation_angular_peak_angle_deg=0.0,
    generation_angular_width_deg=None,
    generation_collimator_half_angle_deg=None,
    generation_collimator_edge_width_deg=3.0,
    generation_collimator_leakage=0.0,
    generation_skin_thickness_cm=0.0,
    generation_skin_mu_per_cm=0.0,
    generation_detector_intrinsic_efficiency=1.0,
    photon_yield=TC99M_PHOTON_YIELD,
):
    """
    Generate one synthetic multi-source experiment.

    All source positions, detector offsets, and scan dimensions use centimeters.

    orientation_mode:
        - "fixed": keep detector pointing in one direction (default).
        - "towards_target": re-aim detector towards trajectory_center each measurement.

    trajectory_mode:
        - "grid": current one-sided scan.
        - "line": one left-to-right scan line at trajectory_center height.
        - "around_center": detector positions orbit around trajectory_center.
        - "around_center_grid": several around_center arcs stacked along Z.

    fixed_view_direction:
        3D vector for "fixed" mode, e.g. (0, 1, 0) or (1, 0, 0).

    Each source is given by its activity in MBq ("activity_mbq"). It is converted
    to emitted photons per second with photon_yield (photons of the detected line
    per decay, e.g. 0.885 for the 140 keV line of Tc-99m):
        strength_per_second [photons/s] = activity_mbq * 1e6 * photon_yield

    background_mean_per_second and strength_per_second are rates. They are
    multiplied by measurement_duration_seconds to generate counts for one
    measurement, so "strength" is the number of photons emitted per measurement.

    The output keeps true_sources as a list because multi-point algorithms may
    reconstruct a map rather than one estimated position.
    """
    rng = np.random.default_rng(seed)

    geometry = make_detector_geometry(num_channels=num_channels, diode_pitch=diode_pitch)
    num_channels = len(geometry["diode_positions_local"])

    if not source_specs:
        raise ValueError("source_specs must contain at least one source.")

    measurement_duration_seconds = float(measurement_duration_seconds)
    if measurement_duration_seconds <= 0.0:
        raise ValueError("measurement_duration_seconds must be > 0.")

    photon_yield = float(photon_yield)
    if photon_yield <= 0.0:
        raise ValueError("photon_yield must be > 0.")

    true_sources = []
    for source_index, source in enumerate(source_specs, start=1):
        if "activity_mbq" not in source:
            raise KeyError(
                f"source_specs[{source_index}] must define activity_mbq."
            )
        activity_mbq = float(source["activity_mbq"])
        if activity_mbq < 0.0:
            raise ValueError("source activity_mbq must be >= 0.")
        strength_per_second = activity_mbq_to_photons_per_second(activity_mbq, photon_yield)
        spread_cm = float(source.get("spread_cm", 0.0))
        if spread_cm < 0.0:
            raise ValueError("source spread_cm must be >= 0.")
        strength = strength_per_second * measurement_duration_seconds
        components = gaussian_source_components(
            position=source["position"],
            strength=strength,
            spread_cm=spread_cm,
        )
        true_sources.append(
            {
                "position": np.array(source["position"], dtype=float),
                "activity_mbq": activity_mbq,
                "strength_per_second": strength_per_second,
                "strength": strength,
                "spread_cm": spread_cm,
                "components": components,
            }
        )
    if trajectory_center is None:
        raise ValueError("trajectory_center must be provided explicitly.")
    trajectory_center = np.array(trajectory_center, dtype=float)

    background_mean = float(background_mean_per_second) * measurement_duration_seconds
    background_channel_std = float(background_channel_std_per_second) * measurement_duration_seconds

    true_backgrounds = rng.normal(
        loc=background_mean,
        scale=background_channel_std,
        size=num_channels,
    )
    true_channel_scales = rng.normal(
        loc=channel_scale_mean,
        scale=channel_scale_std,
        size=num_channels,
    )

    rotations, translations = make_detector_trajectory(
        geometry=geometry,
        trajectory_center=trajectory_center,
        num_measurements=num_measurements,
        rng=rng,
        trajectory_mode=trajectory_mode,
        angular_jitter_deg=angular_jitter_deg,
        lateral_span=lateral_span,
        vertical_span=vertical_span,
        base_distance=base_distance,
        distance_span=distance_span,
        orbit_radius=orbit_radius,
        orbit_radius_span=orbit_radius_span,
        orbit_angle_span_deg=orbit_angle_span_deg,
        orbit_start_angle_deg=orbit_start_angle_deg,
        orbit_vertical_span=orbit_vertical_span,
        orientation_mode=orientation_mode,
        fixed_view_direction=fixed_view_direction,
        fixed_sweep_z_range_deg=fixed_sweep_z_range_deg,
        fixed_sweep_x_range_deg=fixed_sweep_x_range_deg,
    )
    search_volume = derive_search_volume_from_trajectory_cylinder(
        trajectory_center=trajectory_center,
        search_radius=search_radius,
        cylinder_height=cylinder_height,
    )

    mean_counts = expected_counts_multi_source(
        sources=true_sources,
        geometry=geometry,
        rotations=rotations,
        translations=translations,
        channel_scales=true_channel_scales,
        backgrounds=true_backgrounds,
        distance_power=generation_distance_power,
        angular_peak_angle_deg=generation_angular_peak_angle_deg,
        angular_width_deg=generation_angular_width_deg,
        collimator_half_angle_deg=generation_collimator_half_angle_deg,
        collimator_edge_width_deg=generation_collimator_edge_width_deg,
        collimator_leakage=generation_collimator_leakage,
        skin_thickness_cm=generation_skin_thickness_cm,
        skin_mu_per_cm=generation_skin_mu_per_cm,
        detector_intrinsic_efficiency=generation_detector_intrinsic_efficiency,
    )

    noisy_counts = rng.poisson(mean_counts).astype(float)

    return {
        "counts": noisy_counts,
        "mean_counts": mean_counts,
        "rotations": rotations,
        "translations": translations,
        "geometry": geometry,
        "true_sources": true_sources,
        "trajectory_center": trajectory_center,
        "search_min": np.array(search_volume["search_min"], dtype=float),
        "search_max": np.array(search_volume["search_max"], dtype=float),
        "search_radius": search_volume["search_radius"],
        "cylinder_height": search_volume["cylinder_height"],
        "true_backgrounds": true_backgrounds,
        "true_channel_scales": true_channel_scales,
        "generation_distance_power": generation_distance_power,
        "generation_angular_peak_angle_deg": generation_angular_peak_angle_deg,
        "generation_angular_width_deg": generation_angular_width_deg,
        "generation_collimator_half_angle_deg": generation_collimator_half_angle_deg,
        "generation_collimator_edge_width_deg": generation_collimator_edge_width_deg,
        "generation_collimator_leakage": generation_collimator_leakage,
        "generation_skin_thickness_cm": generation_skin_thickness_cm,
        "generation_skin_mu_per_cm": generation_skin_mu_per_cm,
        "generation_detector_intrinsic_efficiency": generation_detector_intrinsic_efficiency,
        "measurement_duration_seconds": measurement_duration_seconds,
        "photon_yield": photon_yield,
        "background_mean_per_second": background_mean_per_second,
        "background_mean": background_mean,
        "background_channel_std_per_second": background_channel_std_per_second,
        "background_channel_std": background_channel_std,
        "channel_scale_mean": channel_scale_mean,
        "channel_scale_std": channel_scale_std,
        "trajectory_mode": trajectory_mode,
    }
