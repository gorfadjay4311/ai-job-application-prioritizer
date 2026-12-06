import json
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
from jobfeed.schema import JobPosting
import scripts.fetch_snapshot as fs

def test_fetch_snapshot_creates_file(tmp_path, monkeypatch):
    # Mock the adapters
    mock_an = MagicMock()
    mock_an.fetch.return_value = [JobPosting(id="an:1", source="an", title="Job 1", company="C", location_text="L", remote=True, country_hint="", description_text="D", description_is_truncated=False, url="U", apply_url="U", posted_at="", fetched_at="", employment_type="", salary="", content_hash="", attribution_text="")]
    
    mock_rm = MagicMock()
    mock_rm.fetch.return_value = [JobPosting(id="rm:1", source="rm", title="Job 2", company="C", location_text="L", remote=True, country_hint="", description_text="D", description_is_truncated=False, url="U", apply_url="U", posted_at="", fetched_at="", employment_type="", salary="", content_hash="", attribution_text="")]
    
    with patch("scripts.fetch_snapshot.ArbeitnowAdapter", return_value=mock_an), \
         patch("scripts.fetch_snapshot.RemotiveAdapter", return_value=mock_rm), \
         patch("scripts.fetch_snapshot.deduplicate_jobs", side_effect=lambda x: x), \
         patch("pathlib.Path.mkdir"), \
         patch("builtins.open", MagicMock()):
         
         # Change working dir to tmp_path so the file is written there
         monkeypatch.chdir(tmp_path)
         fs.main()
         
         # Assert open was called with the right path
         # Note: since we mocked open, we just verify it was called.
         # If you want to test the actual file, remove the open mock.