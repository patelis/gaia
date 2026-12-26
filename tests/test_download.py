"""Tests for download_task_file: HTTP retry, caching, error paths."""
import pytest
import requests

from gaia.utils import download_task_file


BASE_URL = "https://api.example.com"
TASK_ID = "task-1"
FILE_NAME = "thing.txt"
URL = f"{BASE_URL}/files/{TASK_ID}"


@pytest.fixture(autouse=True)
def fast_sleep(monkeypatch):
    """Skip exponential-backoff sleeps so the test suite stays fast."""
    monkeypatch.setattr("gaia.utils.time.sleep", lambda _s: None)


def test_success_writes_file_and_returns_path(requests_mock, tmp_path):
    requests_mock.get(URL, content=b"hello bytes")
    local_path, err = download_task_file(
        task_id=TASK_ID, file_name=FILE_NAME,
        base_url=BASE_URL, files_dir=str(tmp_path),
    )
    assert err == ""
    assert local_path == str(tmp_path / TASK_ID / FILE_NAME)
    assert (tmp_path / TASK_ID / FILE_NAME).read_bytes() == b"hello bytes"
    assert requests_mock.call_count == 1


def test_404_is_terminal_no_retry(requests_mock, tmp_path):
    requests_mock.get(URL, status_code=404)
    local_path, err = download_task_file(
        task_id=TASK_ID, file_name=FILE_NAME,
        base_url=BASE_URL, files_dir=str(tmp_path),
    )
    assert local_path is None
    assert "HTTP 404" in err
    assert requests_mock.call_count == 1  # no retries on 4xx


def test_5xx_then_200_succeeds(requests_mock, tmp_path):
    requests_mock.get(URL, [
        {"status_code": 500},
        {"content": b"ok"},
    ])
    local_path, err = download_task_file(
        task_id=TASK_ID, file_name=FILE_NAME,
        base_url=BASE_URL, files_dir=str(tmp_path),
    )
    assert err == ""
    assert local_path is not None
    assert (tmp_path / TASK_ID / FILE_NAME).read_bytes() == b"ok"
    assert requests_mock.call_count == 2


def test_5xx_exhausts_retries(requests_mock, tmp_path):
    requests_mock.get(URL, status_code=500)
    local_path, err = download_task_file(
        task_id=TASK_ID, file_name=FILE_NAME,
        base_url=BASE_URL, files_dir=str(tmp_path),
        max_retries=3,
    )
    assert local_path is None
    assert "all 3 attempts failed" in err
    assert requests_mock.call_count == 3


def test_empty_body_is_treated_as_failure_and_retried(requests_mock, tmp_path):
    requests_mock.get(URL, content=b"")
    local_path, err = download_task_file(
        task_id=TASK_ID, file_name=FILE_NAME,
        base_url=BASE_URL, files_dir=str(tmp_path),
        max_retries=2,
    )
    assert local_path is None
    assert "empty body" in err
    assert requests_mock.call_count == 2


def test_cache_hit_skips_http(requests_mock, tmp_path):
    # Pre-populate the cache.
    cache_dir = tmp_path / TASK_ID
    cache_dir.mkdir(parents=True)
    cached = cache_dir / FILE_NAME
    cached.write_bytes(b"already here")

    requests_mock.get(URL, content=b"should not be fetched")
    local_path, err = download_task_file(
        task_id=TASK_ID, file_name=FILE_NAME,
        base_url=BASE_URL, files_dir=str(tmp_path),
    )
    assert err == ""
    assert local_path == str(cached)
    assert cached.read_bytes() == b"already here"
    assert requests_mock.call_count == 0


def test_missing_task_id(tmp_path):
    local_path, err = download_task_file(
        task_id="", file_name=FILE_NAME,
        base_url=BASE_URL, files_dir=str(tmp_path),
    )
    assert local_path is None
    assert err == "missing task_id or file_name"


def test_missing_file_name(tmp_path):
    local_path, err = download_task_file(
        task_id=TASK_ID, file_name="",
        base_url=BASE_URL, files_dir=str(tmp_path),
    )
    assert local_path is None
    assert err == "missing task_id or file_name"


def test_connection_error_is_retried(requests_mock, tmp_path):
    requests_mock.get(URL, exc=requests.exceptions.ConnectionError("boom"))
    local_path, err = download_task_file(
        task_id=TASK_ID, file_name=FILE_NAME,
        base_url=BASE_URL, files_dir=str(tmp_path),
        max_retries=3,
    )
    assert local_path is None
    assert "all 3 attempts failed" in err
    assert "ConnectionError" in err
    assert requests_mock.call_count == 3
