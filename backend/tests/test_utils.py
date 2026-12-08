from datetime import datetime, timedelta, timezone

from app.core.utils import utc_now_iso


def test_utc_now_iso_is_current_utc():
    parsed = datetime.fromisoformat(utc_now_iso())

    assert parsed.utcoffset() == timedelta(0)
    assert abs(datetime.now(timezone.utc) - parsed) < timedelta(seconds=5)
