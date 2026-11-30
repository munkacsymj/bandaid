"""
Unit tests for the bundled Celestron Origin instrument profile.

The header below is copied from a raw Origin Light frame (firmware 1.4.6084).
The tests pin that the profile is bundled, that it auto-detects Origin frames
and only those, and that its ``header_map`` resolves that header, including
the conversion of the local ``DATE-OBS`` to UTC.
"""

import pytest
from astropy.io import fits

from bandaid.exceptions import FrameMetadataError
from bandaid.instruments import detect_instrument, load_instrument
from bandaid.photometry import metadata_from_header

ORIGIN_HEADER = {
    "NAXIS1": 3856,
    "NAXIS2": 2180,
    "CREATOR": "Origin 1.4.6084",
    "DATE-OBS": "2026-08-29T20:43:43",
    "TIMEZONE": "-0400",
    "EXPTIME": 10.0,
    "ISOSPEED": 100,
    "EGAIN": 2.793,
    "CAMERA": "Origin678C-f27cc84275dc341b5",
    "TELESCOP": "RASA6",
    "MOUNT": "Origin",
    "LATITUDE": 42.8210616872433,
    "LONGITUD": -73.8774910072587,
    "ALTITUDE": 0.0,
    "OBJECT": "V426 Ophiuchi",
    "EQUINOX": 2000.0,
    "RA": 271.971806287803,
    "DEC": 5.86992001604374,
    "AIRMASS": 1.25179235652298,
    "FILTER": "Clear",
    "BAYERPAT": "GBRG",
}

EXPECTED_PIXSCALE = 1.2315


@pytest.fixture
def header():
    """A FITS header holding the Origin keywords."""
    return fits.Header(ORIGIN_HEADER)


@pytest.fixture
def profile():
    """The bundled Origin profile."""
    return load_instrument("Origin")


class TestOriginProfile:
    """The bundled Origin profile's settings."""

    def test_loads_by_name(self, profile):
        """``load_instrument`` finds the bundled profile."""
        assert profile.name == "Origin"

    def test_detected_from_its_header(self, header):
        """An Origin frame auto-detects as the Origin."""
        assert detect_instrument(header).name == "Origin"

    def test_detection_ignores_firmware_version(self, header):
        """Detection does not depend on the firmware version in CREATOR."""
        header["CREATOR"] = "Origin 9.9.9999"
        assert detect_instrument(header).name == "Origin"

    def test_seestar_frame_is_not_an_origin(self):
        """A Seestar header still detects as the Seestar."""
        seestar = fits.Header({"INSTRUME": "Seestar S50"})
        assert detect_instrument(seestar).name == "Seestar50"

    def test_reads_local_time_and_j2000_pointing(self, profile):
        """DATE-OBS is local time; the pointing is FK5 J2000."""
        assert profile.obs_time_zone == "local"
        assert profile.obs_time_marks == "start"
        assert profile.header_frame == "fk5"
        assert profile.header_equinox == "J2000"

    def test_pixscale_matches_the_optics(self, profile):
        """2.0 um pixels at 335 mm focal length."""
        optics = 2.0e-3 / 335.0 * 206264.806
        assert profile.header_map["pixscale"] == pytest.approx(optics, abs=1e-3)
        assert profile.header_map["pixscale"] == pytest.approx(EXPECTED_PIXSCALE)

    def test_runs_no_star_flaggers(self, profile):
        """The Seestar core-replacement flagger does not apply."""
        assert profile.star_flaggers == ()


class TestOriginMetadata:
    """``metadata_from_header`` with the Origin profile."""

    def test_local_time_becomes_utc(self, header, profile):
        """20:43:43 at UTC-4 is 00:43:43 UTC the next day."""
        metadata = metadata_from_header(header, profile=profile, time_zone=-4.0)
        assert metadata["obs_time"] == "2026-08-30T00:43:43"

    def test_needs_a_time_zone(self, header, profile):
        """Without a time zone the local DATE-OBS cannot be converted."""
        with pytest.raises(FrameMetadataError, match="time_zone"):
            metadata_from_header(header, profile=profile)

    def test_resolves_the_header(self, header, profile):
        """Site, pointing, exposure and identity come from the header."""
        metadata = metadata_from_header(header, profile=profile, time_zone=-4.0)
        assert metadata["site_lat"] == ORIGIN_HEADER["LATITUDE"]
        assert metadata["site_lon"] == ORIGIN_HEADER["LONGITUD"]
        assert metadata["ra"] == ORIGIN_HEADER["RA"]
        assert metadata["dec"] == ORIGIN_HEADER["DEC"]
        assert metadata["exposure"] == ORIGIN_HEADER["EXPTIME"]
        assert metadata["airmass"] == ORIGIN_HEADER["AIRMASS"]
        assert metadata["bayerpat"] == "GBRG"
        assert metadata["object"] == "V426 Ophiuchi"
        assert metadata["block_filter"] == "Clear"
        assert metadata["width"] == ORIGIN_HEADER["NAXIS1"]
        assert metadata["height"] == ORIGIN_HEADER["NAXIS2"]

    def test_telescope_identity(self, header, profile):
        """Model and firmware come from CREATOR; system_id is the camera."""
        metadata = metadata_from_header(header, profile=profile, time_zone=-4.0)
        assert metadata["tel_manufac"] == "Celestron"
        assert metadata["tel_model"] == "Origin"
        assert metadata["tel_firmware"] == "1.4.6084"
        assert metadata["system_id"] == ORIGIN_HEADER["CAMERA"]

    def test_raw_frame_is_a_single_exposure(self, header, profile):
        """Raw Light frames have no STACKCNT, so the stack defaults to 1."""
        metadata = metadata_from_header(header, profile=profile, time_zone=-4.0)
        assert metadata["stack"] == 1
