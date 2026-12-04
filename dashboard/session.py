"""Dataset-scoped dashboard requests without stale cross-session caching."""
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from dashboard.api_client import get_json, post_json


def dataset_url(path, dataset_id, **params):
    parsed = urlsplit(path)
    if parsed.scheme or parsed.netloc or not parsed.path.startswith("/api/"):
        raise ValueError("Expected a relative API endpoint")
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.update({key: value for key, value in params.items() if value is not None})
    query.pop("dataset", None)
    if dataset_id != "nyc311":
        query["dataset"] = dataset_id
    return urlunsplit(("", "", parsed.path, urlencode(query), ""))


class DashboardSession:
    def __init__(self, base, dataset_id):
        self.base = base
        self.dataset_id = dataset_id
        self._responses = {}

    def get(self, path, timeout=20, **params):
        url = dataset_url(path, self.dataset_id, **params)
        if url not in self._responses:
            self._responses[url] = get_json(self.base, url, timeout)
        return self._responses[url]

    def post(self, path, payload, timeout=30):
        return post_json(self.base, dataset_url(path, self.dataset_id), payload, timeout)
