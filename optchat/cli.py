"""Profile setup, status and portable archive browsing through native Hermes CLI registration."""
import base64
import html
import json
import sqlite3
from bisect import bisect_left
from contextlib import closing
from pathlib import Path

from .store import archive_directory, leaf_text
from .images import WIRE_MIMES


def setup(parser):
    parser.add_argument("action",choices=["setup","status","export"])
    parser.add_argument("--session",help="Hermes session ID (status lists all if omitted)")
    parser.add_argument("--output",type=Path,help="HTML output file for export")
    parser.add_argument("--include-images",action="store_true",
                        help="Embed cached pictures in the HTML, including retired messages. This can make the file large.")


def handle(args):
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    if getattr(args,"include_images",False) and args.action != "export":
        raise ValueError("--include-images requires export")
    if args.action == "setup":
        from .configure import prepare_configuration, write_configuration
        config, cfg = prepare_configuration(home)
        backup = f" Configuration backup: {home/'config.before-optchat.yaml'}." if config.exists() else ""
        write_configuration(config,cfg)
        print(f"Configured OptChat in {home}.{backup}")
        return
    root = home/"optchat"
    if args.action == "export" and (not args.session or not args.output):
        raise ValueError("Export requires --session and --output")
    targeted = archive_directory(root,args.session)/"chat.db" if args.session else None
    if targeted is not None and not targeted.is_file():
        raise ValueError("No OptChat archive for that session")
    results = []
    for path in [targeted] if targeted is not None else sorted(root.glob("*/chat.db")):
        try:
            with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as conn:
                conn.row_factory = sqlite3.Row
                results.append(inspect_archive(conn,path,args))
        except (sqlite3.Error,ValueError,KeyError,TypeError) as exc:
            if targeted is not None:
                raise ValueError(f"Cannot read OptChat archive {path}: {exc}") from exc
            results.append({"archive":str(path),"error":str(exc)})
    print(json.dumps(results,indent=2))


def inspect_archive(conn, path, args):
    # A read-only SQLite connection alone would take a new snapshot for every query.
    if not conn.in_transaction:
        with conn:
            conn.execute("BEGIN")
            return read_archive(conn,path,args)
    return read_archive(conn,path,args)


def read_archive(conn, path, args):
    row = conn.execute("SELECT value FROM meta WHERE key='session'").fetchone()
    if not row or args.session and row[0] != args.session:
        raise ValueError("Archive session record is missing or does not match")
    session = row[0]
    events = conn.execute("SELECT count(*) FROM events").fetchone()[0]
    nodes = conn.execute("SELECT count(*) FROM nodes").fetchone()[0]
    meta = dict(conn.execute("SELECT key,value FROM meta"))
    boundary,policy = meta.get("summary_boundary","event"),meta.get("compression_policy","eager")
    parts = conn.execute("SELECT v.start,v.n,n.text FROM view v LEFT JOIN nodes n ON n.start=v.start AND n.n=v.n ORDER BY v.start").fetchall()
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    retired = conn.execute("SELECT count(*) FROM hidden_events").fetchone()[0] if "hidden_events" in tables else 0
    calls, failures, seconds, cost = 0, 0, 0, 0
    for metrics, in conn.execute("SELECT metrics FROM attempts"):
        attempt = json.loads(metrics)
        calls += attempt.get("usage_accounted",True)
        failures += attempt.get("failed",False)
        seconds += attempt.get("seconds",0)
        amount = attempt.get("usage",{}).get("cost_usd")
        cost = cost+amount if cost is not None and amount is not None else None
    result = {"session":session,"events":events,"nodes":nodes,"view_parts":len(parts),
                    "active_events":events-retired,"retired_events":retired,"failed_summary_calls":failures,
                    "summary_boundary":boundary,"compression_policy":policy,"batching":meta.get("batching","off"),
                    "chunk_limit":meta.get("chunk_limit","bytes"),
                    "raw_view_parts":sum(p["text"] is None and p["n"] == 1 and policy == "on_demand" for p in parts),
                    "pending_view_parts":sum(p["text"] is None and (policy != "on_demand" or p["n"] > 1) for p in parts),
                    "summary_calls":calls,"summary_seconds":seconds,"summary_cost_usd":cost,
                    "archive":str(path)}
    if args.action == "export":
        hidden = {r[0] for r in conn.execute("SELECT id FROM hidden_events")} if retired else set()
        recovered = dict(conn.execute("SELECT event,before_event FROM recovered")) if "recovered" in tables else {}
        units = [r[0] for r in conn.execute("SELECT id FROM hidden_units ORDER BY id")] if "hidden_units" in tables else sorted(hidden)
        def status(start,n):
            count = bisect_left(units,start+n)-bisect_left(units,start)
            return " · Retired" if count == n else " · Includes retired history" if count else ""
        include = getattr(args,"include_images",False)
        images = conn.execute("SELECT count(*) FROM images").fetchone()[0] if "images" in tables else 0
        embedded = 0
        def escaped(text):
            return html.escape(str(text))
        with args.output.open("w",encoding="utf-8") as out:
            out.write('<!doctype html><meta charset="utf-8"><title>OptChat archive</title><style>body{max-width:1000px;margin:2em auto;padding:1em;font:16px system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere}details{margin:1em 0}</style>')
            out.write("<h1>"+escaped(session)+"</h1><h2>Overview</h2>")
            out.write(f"<p>{events-retired} active originals · {retired} retired originals</p>")
            if images and not include:
                out.write("<p>Cached pictures are omitted. Export with --include-images to embed them.</p>")
            for p in parts:
                text = p["text"]
                if text is None and policy == "on_demand" and p["n"] == 1:
                    text = leaf_text(conn,boundary,p["start"],raw=True)
                anchor = "leaf" if boundary == "user_turn" else "m"
                out.write(f'<p><a href="#{anchor}{p["start"]}">{p["start"]}+{p["n"]}</a> '+escaped(text if text is not None else "summary pending")+"</p>")
            out.write("<h2>Originals</h2>")
            for r in conn.execute("SELECT * FROM events ORDER BY id"):
                label = " · Retired" if r["id"] in hidden else ""
                if r["id"] in recovered:
                    label += f' · Recovered before event {recovered[r["id"]]}'
                out.write(f'<details id="m{r["id"]}"><summary>{r["id"]}{label} · '+escaped(r["kind"])+" · "+escaped(r["date"])+"</summary><pre>"+escaped(r["text"])+"</pre>")
                if images and include:
                    for ordinal,mime,data in conn.execute("SELECT ordinal,mime,data FROM images WHERE event=? ORDER BY ordinal",(r["id"],)):
                        if mime in WIRE_MIMES and data:
                            url = "data:"+mime+";base64,"+base64.b64encode(data).decode("ascii")
                            out.write(f'<img loading="lazy" style="max-width:100%" alt="Image {ordinal+1}" src="{url}">')
                            embedded += 1
                        else:
                            out.write(f"<p>Image {ordinal+1} unavailable in this export.</p>")
                out.write("<details><summary>Original payload</summary><pre>"+escaped(r["payload"])+"</pre></details></details>")
            result.update(embedded_images=embedded,omitted_images=images-embedded)
            if images:
                out.write(f"<p>{embedded} cached pictures embedded · {images-embedded} omitted</p>")
            if boundary == "user_turn":
                out.write("<h2>Turn chunks</h2>")
                for r in conn.execute("SELECT * FROM leaves ORDER BY id"):
                    out.write(f'<details id="leaf{r["id"]}"><summary>Leaf {r["id"]}{status(r["id"],1)}</summary><pre>'+escaped(r["source"])+"</pre><p>Originals: ")
                    for event_id in range(r["event_start"],r["event_stop"]):
                        out.write(f'<a href="#m{event_id}">{event_id}</a> ')
                    out.write(f'</p><p>First offset: {r["start_offset"]}; last offset: {r["stop_offset"]}.</p></details>')
            out.write("<h2>Summary tree</h2>")
            for r in conn.execute("SELECT start,n,text FROM nodes ORDER BY n DESC,start"):
                out.write(f'<details><summary>{r["start"]}+{r["n"]}{status(r["start"],r["n"])}</summary><pre>'+escaped(r["text"])+"</pre></details>")
            out.write("<h2>Admission journal</h2>")
            for r in conn.execute("SELECT source,payload FROM raw_activity ORDER BY rowid"):
                out.write("<details><summary>"+escaped(r["source"])+"</summary><pre>"+escaped(r["payload"])+"</pre></details>")
    return result
