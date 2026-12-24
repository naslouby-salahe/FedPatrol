import pytest

from fedpatrol.datasets.gotham import device_sites, load_gotham
from fedpatrol.types import DataIntegrityError, FamilyName, SiteCount
from tests.support.raw_data import write_gotham

FAMILIES = ("TCP Scan", "Reporting", "Telnet Brute Force")


def test_devices_of_one_type_form_one_site() -> None:
    write_gotham(FAMILIES)
    prepared = load_gotham()
    assert [site.name for site in prepared.sites] == ["camera", "meter"]
    assert prepared.known_families == ("TCP Scan",)
    assert prepared.validation_families == ("Reporting",)
    assert prepared.test_families == ("Telnet Brute Force",)
    assert set(prepared.attack_origins[FamilyName("TCP Scan")]) == {"camera"}


def test_flows_repeated_across_devices_of_a_type_are_kept_once() -> None:
    write_gotham(FAMILIES)
    site = load_gotham().sites[0]
    parts = (site.bootstrap, site.threshold, site.stream, site.test)
    assert sum(len(part) for part in parts) == 210


def test_single_devices_become_sites_and_small_ones_are_skipped() -> None:
    write_gotham(FAMILIES)
    prepared = device_sites(SiteCount(2))
    assert [site.name for site in prepared.sites] == ["camera-1", "meter-1"]
    assert set(prepared.attack_origins[FamilyName("Reporting")]) == {"camera-1"}


def test_a_larger_federation_contains_the_smaller_one() -> None:
    write_gotham(FAMILIES)
    small = {site.name for site in device_sites(SiteCount(1)).sites}
    assert small < {site.name for site in device_sites(SiteCount(2)).sites}


def test_attacks_do_not_depend_on_the_chosen_devices() -> None:
    write_gotham(FAMILIES)
    assert set(device_sites(SiteCount(1)).attacks) == set(FAMILIES)


def test_more_sites_than_usable_devices_are_refused() -> None:
    write_gotham(FAMILIES)
    with pytest.raises(DataIntegrityError, match="2 Gotham devices"):
        device_sites(SiteCount(3))
