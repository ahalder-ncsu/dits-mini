"""Stop the Viser page from moving its camera with the flight keys.

Viser has no setting for this, so we serve a copy of its page with a small script added. The
installed package is not modified. Written for viser 1.1.1 (pinned in requirements.txt).
Python still reads the keys for flying, because it gets them from the operating system."""
import tempfile
from pathlib import Path
import viser

SCRIPT = """<script>
(() => {
  const keys = new Set(["ArrowUp","ArrowDown","ArrowLeft","ArrowRight",
                       "KeyW","KeyA","KeyS","KeyD","KeyQ","KeyE","Space"]);
  const block = (e) => {
    const t = e.target;
    const typing = t && (t.tagName === "TEXTAREA" || (t.tagName === "INPUT" && !t.readOnly
                   && ["text", "number", "search"].includes(t.type)));
    if (!typing && keys.has(e.code)) { e.preventDefault(); e.stopImmediatePropagation(); }
  };
  window.addEventListener("keydown", block, true);
  window.addEventListener("keyup", block, true);
})();
</script>"""


def start_server(port):
    """A ViserServer whose page ignores the flight keys."""
    source = Path(viser.__file__).parent / "client" / "build" / "index.html"
    folder = Path(tempfile.mkdtemp(prefix="dits_viewer_"))
    page = source.read_text(encoding="utf-8").replace("<head>", "<head>" + SCRIPT, 1)
    (folder / "index.html").write_text(page, encoding="utf-8")

    server_class = viser.infra.WebsockServer
    original = server_class.__init__

    def init(self, *args, **kwargs):
        kwargs["http_server_root"] = folder
        original(self, *args, **kwargs)

    server_class.__init__ = init
    try:
        return viser.ViserServer(port=port)
    finally:
        server_class.__init__ = original