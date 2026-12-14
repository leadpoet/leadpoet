import subtensor_events_fixtures as archives


def test_measure_once_per_archive_without_sharing_mutations(tmp_path, monkeypatch):
    measured = []

    def measure(fixture):
        measured.append(fixture["block"][0])
        return {"profile": [fixture["block"][0]]}

    monkeypatch.setattr(archives, "profile_from_fixture", measure)
    path = tmp_path / "archive.json"
    path.write_bytes(b'{"block":[1]}')
    fixture, profile = archives.measured_fixture(path)
    fixture["block"].clear()
    profile["profile"].clear()
    assert archives.measured_fixture(path) == ({"block": [1]}, {"profile": [1]})
    assert measured == [1]

    path.write_bytes(b'{"block":[2]}')
    assert archives.measured_fixture(path) == ({"block": [2]}, {"profile": [2]})
    assert measured == [1, 2]
