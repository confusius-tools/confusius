"""Integration tests for AUTCDAT to Zarr conversion."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import zarr

import confusius as cf
from confusius.io.autc import convert_autc_dats_to_zarr

_SPACING = (0.4, 4.0, 2.0)
"""Voxel spacing `(k, j, i)` in millimeters passed to every conversion."""


class TestAUTCConversion:
    """Integration tests for AUTCDAT conversion to Zarr."""

    def test_conversion_writes_iq_geometry_time_and_metadata(
        self, synthetic_autc_session: Path, synthetic_autc_iq: np.ndarray, tmp_path
    ) -> None:
        """A full conversion reloads with every sample, the grid, times, and attrs."""
        output_path = tmp_path / "output.zarr"

        convert_autc_dats_to_zarr(
            synthetic_autc_session,
            output_path,
            spacing=_SPACING,
            origin=(0.5, 1.0, -3.0),
            transmit_frequency=3000000.0,
            probe_n_elements=64,
            probe_pitch=0.00025,
            beamforming_sound_velocity=1480.0,
            plane_wave_angles=np.array([-15.0, 0.0, 15.0]),
            compound_sampling_frequency=500.0,
            pulse_repetition_frequency=1500.0,
            beamforming_method="Fourier",
            # Block start times, as extracted by rig-specific utilities.
            block_times=np.array([1.0, 3.0, 5.0, 7.0]),
            show_progress=False,
        )

        with cf.io.load(output_path) as iq:
            assert iq.dims == ("time", "k", "j", "i")
            assert iq.dtype == np.complex64
            np.testing.assert_array_equal(iq.values, synthetic_autc_iq)
            np.testing.assert_allclose(
                iq.vd.voxel_to_world,
                [
                    [0.4, 0.0, 0.0, 0.5],
                    [0.0, 4.0, 0.0, 1.0],
                    [0.0, 0.0, 2.0, -3.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            )
            assert iq.vd.world_units == "mm"
            # Three frames per block, 2 ms apart at 500 Hz.
            np.testing.assert_allclose(
                iq.coords["time"].values,
                [1, 1.002, 1.004, 3, 3.002, 3.004, 5, 5.002, 5.004, 7, 7.002, 7.004],
            )
            assert iq.coords["time"].attrs == {
                "units": "s",
                "long_name": "Time",
                "volume_acquisition_reference": "start",
                # Three plane waves at 1500 Hz.
                "volume_acquisition_duration": pytest.approx(0.002),
            }
            assert iq.attrs == {
                "transmit_frequency": 3000000.0,
                "probe_number_of_elements": 64,
                "probe_pitch": 0.00025,
                "beamforming_sound_velocity": 1480.0,
                "plane_wave_angles": [-15.0, 0.0, 15.0],
                "compound_sampling_frequency": 500.0,
                "pulse_repetition_frequency": 1500.0,
                "beamforming_method": "Fourier",
            }

    @pytest.mark.parametrize(
        ("kwargs", "kept_frames", "expected_times"),
        [
            pytest.param({}, slice(None), np.arange(12.0), id="frame-indices"),
            pytest.param(
                {"compound_sampling_frequency": 1000.0},
                slice(None),
                np.arange(12) / 1000.0,
                id="sampling-frequency",
            ),
            # Skipped leading blocks still count towards elapsed time.
            pytest.param(
                {"compound_sampling_frequency": 500.0, "skip_first_blocks": 1},
                slice(3, None),
                np.arange(3, 12) / 500.0,
                id="skip-first",
            ),
            pytest.param(
                {"compound_sampling_frequency": 500.0, "skip_last_blocks": 1},
                slice(None, 9),
                np.arange(9) / 500.0,
                id="skip-last",
            ),
            # Block times are given for the retained blocks only.
            pytest.param(
                {
                    "compound_sampling_frequency": 500.0,
                    "skip_first_blocks": 1,
                    "skip_last_blocks": 1,
                    "block_times": [1.0, 2.0],
                },
                slice(3, 9),
                [1.0, 1.002, 1.004, 2.0, 2.002, 2.004],
                id="skip-both-with-block-times",
            ),
        ],
    )
    def test_retained_blocks_and_time_axis(
        self,
        synthetic_autc_session: Path,
        synthetic_autc_iq: np.ndarray,
        tmp_path,
        kwargs: dict,
        kept_frames: slice,
        expected_times,
    ) -> None:
        """Skipped blocks are left out and time follows the chosen timing source."""
        output_path = tmp_path / "output.zarr"

        convert_autc_dats_to_zarr(
            synthetic_autc_session,
            output_path,
            spacing=_SPACING,
            show_progress=False,
            **kwargs,
        )

        with cf.io.load(output_path) as iq:
            np.testing.assert_array_equal(iq.values, synthetic_autc_iq[kept_frames])
            np.testing.assert_allclose(iq.coords["time"].values, expected_times)

    def test_default_origin_is_probe_centered_at_the_surface(
        self, synthetic_autc_session: Path, tmp_path
    ) -> None:
        """Without `origin`, the grid is centered laterally, half a voxel deep."""
        output_path = tmp_path / "output.zarr"

        convert_autc_dats_to_zarr(
            synthetic_autc_session, output_path, spacing=_SPACING, show_progress=False
        )

        with cf.io.load(output_path) as iq:
            # Four lateral voxels 2 mm apart straddle zero; the first 4 mm deep voxel
            # is centered 2 mm below the probe surface.
            assert iq.vd.origin == {"z": 0.0, "y": 2.0, "x": -3.0}

    def test_existing_output_is_replaced_only_with_overwrite(
        self, synthetic_autc_session: Path, synthetic_autc_iq: np.ndarray, tmp_path
    ) -> None:
        """An existing store is refused by default and replaced with `overwrite`."""
        output_path = tmp_path / "output.zarr"
        convert_autc_dats_to_zarr(
            synthetic_autc_session, output_path, spacing=_SPACING, show_progress=False
        )

        with pytest.raises(FileExistsError):
            convert_autc_dats_to_zarr(
                synthetic_autc_session,
                output_path,
                spacing=_SPACING,
                show_progress=False,
            )
        convert_autc_dats_to_zarr(
            synthetic_autc_session,
            output_path,
            spacing=_SPACING,
            skip_last_blocks=2,
            overwrite=True,
            show_progress=False,
        )

        with cf.io.load(output_path) as iq:
            np.testing.assert_array_equal(iq.values, synthetic_autc_iq[:6])

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            (
                {"block_times": [0.0, 1.0, 2.0, 3.0]},
                "compound_sampling_frequency is required when block_times is provided",
            ),
            (
                {"block_times": [0.0, 1.0], "compound_sampling_frequency": 500.0},
                "block_times length \\(2\\) does not match",
            ),
            ({"spacing": (0.4, 4.0)}, "spacing must have length 3"),
            ({"origin": (0.0, 0.0)}, "origin must have length 3"),
            # The session holds four blocks.
            ({"skip_first_blocks": 2, "skip_last_blocks": 2}, "Cannot skip 4 blocks"),
        ],
    )
    def test_invalid_arguments_raise(
        self,
        synthetic_autc_session: Path,
        tmp_path,
        kwargs: dict[str, Any],
        message: str,
    ) -> None:
        """Inconsistent timing, geometry, or skip arguments are rejected."""
        arguments: dict[str, Any] = {
            "spacing": _SPACING,
            "show_progress": False,
            **kwargs,
        }

        with pytest.raises(ValueError, match=message):
            convert_autc_dats_to_zarr(
                synthetic_autc_session, tmp_path / "output.zarr", **arguments
            )

    def test_zarr_kwargs_handled_by_parameters_are_overridden_with_warning(
        self, synthetic_autc_session: Path, tmp_path
    ) -> None:
        """A `zarr_kwargs` key the function controls is reported and ignored."""
        output_path = tmp_path / "output.zarr"

        with pytest.warns(UserWarning, match="zarr_kwargs contains keys that are"):
            group = convert_autc_dats_to_zarr(
                synthetic_autc_session,
                output_path,
                spacing=_SPACING,
                zarr_kwargs={"shape": (10, 6, 1, 4)},
                show_progress=False,
            )

        iq_array = group["iq"]
        assert isinstance(iq_array, zarr.Array)
        assert iq_array.shape == (12, 1, 6, 4)

    def test_chunks_per_shard_enables_sharding(
        self, synthetic_autc_session: Path, synthetic_autc_iq: np.ndarray, tmp_path
    ) -> None:
        """Shards bundle whole chunks along time and the data still reloads intact."""
        output_path = tmp_path / "output.zarr"

        convert_autc_dats_to_zarr(
            synthetic_autc_session,
            output_path,
            spacing=_SPACING,
            frames_per_chunk=3,
            chunks_per_shard=2,
            show_progress=False,
        )

        iq_array = zarr.open_group(output_path, mode="r")["iq"]
        assert isinstance(iq_array, zarr.Array)
        assert iq_array.chunks == (3, 1, 6, 4)
        assert iq_array.shards == (6, 1, 6, 4)
        with cf.io.load(output_path) as iq:
            np.testing.assert_array_equal(iq.values, synthetic_autc_iq)

    def test_incomplete_store_is_removed_on_error(
        self, synthetic_autc_session: Path, tmp_path
    ) -> None:
        """A failure while writing leaves no partial store behind."""
        output_path = tmp_path / "output.zarr"

        with (
            patch(
                "confusius.io.autc.zarr.consolidate_metadata",
                side_effect=RuntimeError("Simulated failure"),
            ),
            pytest.raises(RuntimeError, match="Simulated failure"),
        ):
            convert_autc_dats_to_zarr(
                synthetic_autc_session,
                output_path,
                spacing=_SPACING,
                show_progress=False,
            )

        assert not output_path.exists()
