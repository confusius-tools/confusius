"""Shared fixtures for I/O unit tests."""

from collections.abc import Iterator

import pytest
from distributed import Client, LocalCluster


@pytest.fixture(scope="session")
def process_client() -> Iterator[Client]:
    """Dask client on a local cluster of two single-threaded worker processes.

    Session-scoped because starting worker processes is slow. The client is not made
    the default scheduler, so only computations submitted through it run on the
    cluster.
    """
    with (
        LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=True,
            dashboard_address=None,
            scheduler_kwargs={"dashboard_address": ":0"},
        ) as cluster,
        Client(cluster, set_as_default=False) as client,
    ):
        yield client
