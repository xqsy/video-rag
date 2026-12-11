import re
from hashlib import sha256


def test_index_references_current_app_module(library):
    client, _ = library
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["cache-control"] == "no-store"
    app_module = client.get("/static/app.js")
    assert app_module.status_code == 200
    version = sha256(app_module.content).hexdigest()[:12]
    assert f'type="module" src="/static/app.js?v={version}"' in page.text
    modules = ["/static/app.js"]
    loaded = set()
    while modules:
        path = modules.pop()
        if path in loaded:
            continue
        module = client.get(path)
        assert module.status_code == 200
        assert module.headers["cache-control"] == "no-cache"
        loaded.add(path)
        imports = re.findall(r'from "\./([^"]+\.js)"', module.text)
        modules.extend(f"/static/{name}" for name in imports)
    assert {"/static/library-chat.js", "/static/video-chat.js", "/static/library.js"} <= loaded

    stylesheets = re.findall(r'<link rel="stylesheet" href="(/static/[^"]+\.css)"', page.text)
    assert stylesheets
    for path in stylesheets:
        stylesheet = client.get(path)
        assert stylesheet.status_code == 200
        assert stylesheet.headers["content-type"].startswith("text/css")
