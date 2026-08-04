import contextlib, urllib.request, io as _io

@contextlib.contextmanager
def wget(url):
    with urllib.request.urlopen(url) as r:
        data = r.read()
    yield _io.BytesIO(data)
