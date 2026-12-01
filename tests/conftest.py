import pytest

from tests.synthetic import make_fake_datasets


@pytest.fixture(scope="session")
def fake_root(tmp_path_factory):
    return make_fake_datasets(tmp_path_factory.mktemp("fake_data"))
