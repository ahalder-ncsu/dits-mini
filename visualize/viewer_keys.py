"""Prevent Viser's browser camera shortcuts from hijacking flight keys.

Serves a patched copy of Viser's index.html (written for viser 1.1.1) without
modifying the installed package; OS-level key presses are still captured by input_devices.py.
"""
import tempfile
from pathlib import Path
import viser

VIEWER_TITLE = "dits-mini Flight Simulator"

# ---------------------------------------------------------------------------
# Task 1: Inject Browser Key-Blocker & Active-Tab Title Script
# ---------------------------------------------------------------------------
SCRIPT = f"""<script>
(() => {{
  const title = "{VIEWER_TITLE}";
  const lockTitle = () => {{ if (document.title !== title) document.title = title; }};
  lockTitle();
  document.addEventListener("DOMContentLoaded", () => {{
    lockTitle();
    const el = document.querySelector("title");
    if (el) new MutationObserver(lockTitle).observe(el, {{ childList: true }});
  }});

  const keys = new Set(["ArrowUp","ArrowDown","ArrowLeft","ArrowRight",
                       "KeyW","KeyA","KeyS","KeyD","KeyQ","KeyE","Space"]);
  const block = (e) => {{
    const t = e.target;
    const typing = t && (t.tagName === "TEXTAREA" || (t.tagName === "INPUT" && !t.readOnly
                   && ["text", "number", "search"].includes(t.type)));
    if (!typing && keys.has(e.code)) {{ e.preventDefault(); e.stopImmediatePropagation(); }}
  }};
  window.addEventListener("keydown", block, true);
  window.addEventListener("keyup", block, true);
}})();
</script>"""


# ---------------------------------------------------------------------------
# Task 2: Launch ViserServer with Patched Static Root
# ---------------------------------------------------------------------------
def start_server(port):
    """Start a ViserServer whose browser page ignores flight-control keys."""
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