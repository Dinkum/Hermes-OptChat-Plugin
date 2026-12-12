"""Append-only originals and nodes; transactional, monotonically coarsening view."""
import fcntl
import hashlib
import heapq
import json
import sqlite3
import threading
import time
from bisect import bisect_left
from pathlib import Path

from .limits import HISTORY_WRAPPER_BYTES, MAX_HISTORY_BYTES, SummaryLimit, framing, measure, utf8_prefix
from .transcript import TranscriptImport, encoded, retry_snapshot, transcript_reader, visible


def size(text):
    return len(text.encode("utf-8"))


def archive_directory(root, session):
    return Path(root)/hashlib.sha256(session.encode()).hexdigest()


def require_aligned_range(start, n, end, message="Require an aligned id+n within the summary tree"):
    if type(start) is not int or type(n) is not int or start < 0 or n < 1 or n & (n-1) or start % n or start+n > end:
        raise ValueError(message)


def leaf_text(db, boundary, start, raw=False):
    """Read projected or exact visible leaf text, including from a read-only export."""
    if boundary == "event":
        event = db.execute("SELECT kind,text FROM events WHERE id=?",(start,)).fetchone()
        if event is None:
            raise ValueError("No such message")
        return event["kind"]+": "+event["text"]
    leaf = db.execute("SELECT * FROM leaves WHERE id=?",(start,)).fetchone()
    if leaf is None:
        raise ValueError("No such summary leaf")
    if not raw:
        return leaf["source"]
    out = []
    for event in db.execute("SELECT id,kind,text FROM events WHERE id>=? AND id<? ORDER BY id",(leaf["event_start"],leaf["event_stop"])):
        a = leaf["start_offset"] if event["id"] == leaf["event_start"] else 0
        b = leaf["stop_offset"] if event["id"] == leaf["event_stop"]-1 else len(event["text"])
        out.append(event["kind"]+": "+event["text"][a:b])
    return "\n".join(out)


VIEW_ACK = "(The view continues in the next message.)"


def merge_priority(end, start, n):
    # Age from the inclusive last message of the sibling pair. Subtracting
    # 2*n-1 is essential: subtracting 2*n just reproduces the old ordering.
    return (end-(start+2*n-1))/(4*n)


class MergeFrontier:
    def __init__(self, parts, end, eligible):
        self.parts, self.end, self.eligible = list(parts), end, eligible
        self.following = list(range(1,len(parts)+1))
        self.preceding = list(range(-1,len(parts)-1))
        self.pairs = []
        for j in range(len(parts)):
            self.offer(j)

    def offer(self, j):
        if j < 0 or j >= len(self.parts) or self.parts[j] is None:
            return
        k = self.following[j]
        start,n = self.parts[j]
        if k >= len(self.parts) or self.parts[k] != (start+n,n) or start % (2*n) or not self.eligible(start,n):
            return
        heapq.heappush(self.pairs,(-merge_priority(self.end,start,n),start,j,k,n))

    def take(self):
        while self.pairs:
            _,start,j,k,n = heapq.heappop(self.pairs)
            if self.parts[j] == (start,n) and self.following[j] == k and self.parts[k] == (start+n,n):
                return j,k,start,n
        return None

    def merge(self, j, k, parent):
        self.parts[j],self.parts[k] = parent,None
        self.following[j] = self.following[k]
        if self.following[k] < len(self.parts):
            self.preceding[self.following[k]] = j
        self.offer(self.preceding[j])
        self.offer(j)


def sticky_head(head, text, split):
    """A line-aligned head of text to end a message at, so caches keyed on message or marker
    boundaries can reuse it next turn. The head stays while text still starts with it (merges
    mostly change the end) and moves when a merge reaches above it or text has grown far past it."""
    if not split:
        return None
    if head and text.startswith(head) and len(text)*split/2 <= len(head) < len(text):
        return head
    cut = text.rfind("\n",0,int(len(text)*split))+1
    return text[:cut] if cut > len("<chat>\n") else None


class Store:
    def __init__(self, root, session, budget, settings=None):
        from .config import Settings
        self.settings = settings or Settings()
        self.root = archive_directory(root,session)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lockfile = open(self.root / "writer.lock", "a+b")
        try:
            fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lockfile.close()
            raise RuntimeError("OptChat archive already has a writer; resume it in the owning Hermes process")
        self.lock = threading.RLock()
        self.db = None
        self.closed = False
        try:
            self.db = sqlite3.connect(self.root / "chat.db", check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            self.initialize(session,budget)
        except BaseException:
            self.close()
            raise

    def initialize(self, session, budget):
        # Legacy nonempty archives use event leaves. Check before changing their schema.
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone():
            row = self.db.execute("SELECT value FROM meta WHERE key='summary_boundary'").fetchone()
            boundary = row[0] if row else "event"
            populated = self.db.execute("SELECT 1 FROM events LIMIT 1").fetchone()
            if populated and boundary != self.settings.summary_boundary:
                raise RuntimeError(f"This archive uses summary_boundary={boundary}; start a new Hermes session for {self.settings.summary_boundary}")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, source TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
                text TEXT NOT NULL, payload TEXT NOT NULL, date REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS nodes (
                start INTEGER, n INTEGER, text TEXT NOT NULL, metrics TEXT NOT NULL,
                PRIMARY KEY(start,n));
            CREATE TABLE IF NOT EXISTS view (start INTEGER PRIMARY KEY, n INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS summary_view (start INTEGER PRIMARY KEY, n INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS hidden_events (id INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS hidden_units (id INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS queued_prompts (row_id INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS recovered (event INTEGER PRIMARY KEY, before_event INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS invocations (
                event INTEGER PRIMARY KEY, call_id TEXT NOT NULL, uid TEXT,
                call_row INTEGER, result_event INTEGER, result_row INTEGER);
            CREATE INDEX IF NOT EXISTS invocation_call ON invocations(call_id,event);
            CREATE INDEX IF NOT EXISTS invocation_uid ON invocations(uid);
            CREATE INDEX IF NOT EXISTS invocation_row ON invocations(call_row);
            CREATE INDEX IF NOT EXISTS invocation_result ON invocations(result_row);
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, start INTEGER, n INTEGER, date REAL, metrics TEXT);
            CREATE TABLE IF NOT EXISTS raw_activity (source TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS images (
                event INTEGER, ordinal INTEGER, mime TEXT, data BLOB, error TEXT,
                PRIMARY KEY(event,ordinal));
            CREATE TABLE IF NOT EXISTS jobs (start INTEGER, n INTEGER, PRIMARY KEY(start,n));
            CREATE TABLE IF NOT EXISTS leaves (
                id INTEGER PRIMARY KEY, event_start INTEGER NOT NULL, event_stop INTEGER NOT NULL,
                start_offset INTEGER NOT NULL, stop_offset INTEGER NOT NULL, source TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS leaves_events ON leaves(event_stop,id);
            CREATE INDEX IF NOT EXISTS jobs_leaf ON jobs(n,start);
            CREATE INDEX IF NOT EXISTS jobs_end ON jobs(start+n,n);
            CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
                BEGIN SELECT RAISE(ABORT,'originals are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
                BEGIN SELECT RAISE(ABORT,'originals are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS nodes_no_update BEFORE UPDATE ON nodes
                BEGIN SELECT RAISE(ABORT,'summaries are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS nodes_no_delete BEFORE DELETE ON nodes
                BEGIN SELECT RAISE(ABORT,'summaries are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS raw_no_update BEFORE UPDATE ON raw_activity
                BEGIN SELECT RAISE(ABORT,'activity is immutable'); END;
            CREATE TRIGGER IF NOT EXISTS raw_no_delete BEFORE DELETE ON raw_activity
                BEGIN SELECT RAISE(ABORT,'activity is immutable'); END;
            CREATE TRIGGER IF NOT EXISTS leaves_no_update BEFORE UPDATE ON leaves
                BEGIN SELECT RAISE(ABORT,'leaf spans are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS leaves_no_delete BEFORE DELETE ON leaves
                BEGIN SELECT RAISE(ABORT,'leaf spans are immutable'); END;
        """)
        self.budget = budget
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta VALUES ('session', ?)", (session,))
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('summary_boundary', ?)",(self.settings.summary_boundary,))
        # One writer holds the lock, so the count is kept in memory instead of scanning per append.
        self.total = self.db.execute("SELECT coalesce(max(id)+1,0) FROM events").fetchone()[0]
        self.has_recovered = bool(self.db.execute("SELECT 1 FROM recovered LIMIT 1").fetchone())
        self.leaf_total = self.db.execute("SELECT coalesce(max(id)+1,0) FROM leaves").fetchone()[0]
        self.summary_completed_end = None
        self.history_end = None
        self.plan_key = None
        self.view_totals = None
        self.configured = False
        self.configure(self.settings)

    def configure(self, settings):
        with self.lock, self.db:
            if self.configured and settings == self.settings:
                return
            boundary = self.db.execute("SELECT value FROM meta WHERE key='summary_boundary'").fetchone()[0]
            if boundary != settings.summary_boundary:
                raise RuntimeError(f"This archive uses summary_boundary={boundary}; start a new Hermes session for {settings.summary_boundary}")
            row = self.db.execute("SELECT value FROM meta WHERE key='compression_policy'").fetchone()
            policy = row[0] if row else "eager"
            self.settings = settings
            unit = self.db.execute("SELECT value FROM meta WHERE key='view_unit'").fetchone()
            if (unit[0] if unit else "bytes") != settings.chunk_limit:
                self.db.execute("DELETE FROM meta WHERE key IN ('view_target','summary_view_target','view_byte_target','summary_view_byte_target')")
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('view_unit',?)",(settings.chunk_limit,))
            if policy != settings.compression_policy:
                # Jobs are derived state. Retain immutable nodes, discard speculative work.
                self.db.execute("DELETE FROM jobs")
            initialized = self.db.execute("SELECT 1 FROM meta WHERE key='jobs_initialized'").fetchone()
            if settings.compression_policy == "eager" and (not initialized or policy != settings.compression_policy):
                table = "events" if boundary == "event" else "leaves"
                ordinary = "AND e.id NOT IN (SELECT event FROM recovered)" if boundary == "event" else ""
                self.db.execute(f"""INSERT OR IGNORE INTO jobs SELECT e.id,1 FROM {table} e
                    LEFT JOIN nodes n ON n.start=e.id AND n.n=1
                    LEFT JOIN hidden_units h ON h.id=e.id WHERE n.start IS NULL AND h.id IS NULL {ordinary}""")
                self.db.execute("""INSERT OR IGNORE INTO jobs SELECT a.start,a.n*2 FROM nodes a
                    JOIN nodes b ON b.start=a.start+a.n AND b.n=a.n
                    LEFT JOIN nodes p ON p.start=a.start AND p.n=a.n*2
                    WHERE a.start % (a.n*2)=0 AND p.start IS NULL
                        AND NOT EXISTS (SELECT 1 FROM hidden_units WHERE id>=a.start AND id<a.start+a.n*2)""")
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('compression_policy',?)",(settings.compression_policy,))
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('batching',?)",(settings.batching,))
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('chunk_limit',?)",(settings.chunk_limit,))
            self.db.execute("INSERT OR IGNORE INTO meta VALUES ('jobs_initialized','1')")
            self.plan_key = None
            self.view_totals = None
            self.configured = True

    def close(self):
        with self.lock:
            if not self.closed:
                if self.db is not None:
                    self.db.close()
                self.lockfile.close()
                self.closed = True

    def count(self):
        return self.total

    def unit_count(self):
        return self.total if self.settings.summary_boundary == "event" else self.leaf_total

    def unit_end(self, event_end):
        if self.settings.summary_boundary == "event":
            return event_end
        with self.lock:
            if self.db.execute("""SELECT 1 FROM leaves WHERE event_start<? AND event_stop>?
                AND id NOT IN (SELECT id FROM hidden_units)""",(event_end,event_end)).fetchone():
                raise RuntimeError("A sealed turn crosses the current input; archive boundary is inconsistent")
            return self.db.execute("""SELECT coalesce(max(id)+1,0) FROM leaves WHERE event_stop<=?
                AND id NOT IN (SELECT id FROM hidden_units)""",(event_end,)).fetchone()[0]

    def seal(self, end):
        """Seal prior turns, including a recovered interrupted turn, never the live suffix."""
        if self.settings.summary_boundary == "event":
            return
        from .chunks import turn_chunks
        with self.lock:
            with self.db:
                start = self.db.execute("""SELECT coalesce(max(event_stop),0) FROM leaves
                    WHERE id NOT IN (SELECT id FROM hidden_units)""").fetchone()[0]
                if end <= start:
                    return
                active = self.db.execute("SELECT value FROM meta WHERE key='active_start'").fetchone()
                active = int(active[0]) if active else end
                events = [dict(r) for r in self.db.execute("""SELECT * FROM events WHERE id>=? AND id<?
                    AND id NOT IN (SELECT id FROM hidden_events)
                    AND id NOT IN (SELECT event FROM recovered) ORDER BY id""",(start,end))]
                groups, group = [], []
                for event in events:
                    # Imported history has no native turn journal. User rows are its best
                    # available boundaries; admitted live turns also include steering rows.
                    if group and (event["id"] != group[-1]["id"]+1 or event["id"] == active
                                  or event["kind"] == "user" and event["id"] < active):
                        groups.append(group)
                        group = []
                    group.append(event)
                if group:
                    groups.append(group)
                leaf_id = self.leaf_total
                for group in groups:
                    for span in turn_chunks(group,self.settings.turn_source_bytes,self.settings.tool_chars):
                        self.db.execute("INSERT INTO leaves VALUES (?,?,?,?,?,?)",(leaf_id,*span))
                        self.db.execute("INSERT INTO view VALUES (?,1)",(leaf_id,))
                        if self.settings.compression_policy == "eager":
                            self.db.execute("INSERT INTO jobs VALUES (?,1)",(leaf_id,))
                        leaf_id += 1
            self.leaf_total = leaf_id
            self.message_boundary()

    def start_turn(self, event_start):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('active_start',?)",(str(event_start),))

    def finish_turn(self):
        self.seal(self.total)
        with self.lock, self.db:
            self.db.execute("DELETE FROM meta WHERE key='active_start'")

    def leaf_source(self, start, raw=False):
        with self.lock:
            return leaf_text(self.db,self.settings.summary_boundary,start,raw)

    def summary_source(self, start):
        source = self.leaf_source(start)
        if self.settings.summary_boundary == "event" and self.event(start)["kind"] in ("tool","echo"):
            from .chunks import capped
            source = capped(source,self.settings.tool_chars)
        return source

    def address(self, start, n):
        return ("leaf:" if self.settings.summary_boundary == "user_turn" else "")+f"{start}+{n}|"

    def append(self, source, kind, text, payload=None, date=None):
        with self.lock:
            with self.db:
                event_id = self.append_event(self.total,source,kind,text,payload,date)
            if event_id == self.total:
                self.total += 1
                self.message_boundary()
            return event_id

    def append_event(self, event_id, source, kind, text, payload, date):
        """Insert under the caller's lock and transaction, using its pending count."""
        old = self.db.execute("SELECT id FROM events WHERE source=?", (source,)).fetchone()
        if old:
            return old[0]
        self.db.execute("INSERT INTO events VALUES (?,?,?,?,?,?)",
                        (event_id,source,kind,text,encoded(payload),time.time() if date is None else date))
        if kind in ("user","talk","echo","work"):
            from .images import capture
            capture(self.db,event_id,payload)
        if self.settings.summary_boundary == "event":
            self.db.execute("INSERT INTO view VALUES (?,1)",(event_id,))
            if self.settings.compression_policy == "eager":
                self.db.execute("INSERT INTO jobs VALUES (?,1)",(event_id,))
        return event_id

    def message_boundary(self):
        if self.settings.compression_policy == "eager" and self.db.execute(
                "SELECT 1 FROM meta WHERE key IN ('view_target','view_byte_target') LIMIT 1").fetchone():
            with self.db:
                self.fit(next_message=True)

    def place_recovered(self, start, stop, before):
        # Late IDs cannot join a binary range with newer decisions. Keep exact
        # originals addressable and show them at their transcript position.
        self.db.executemany("INSERT INTO recovered VALUES (?,?)",((i,before) for i in range(start,stop)))
        self.has_recovered = True
        if self.settings.summary_boundary == "event":
            self.db.execute("DELETE FROM view WHERE start>=? AND start<?",(start,stop))
            self.db.execute("DELETE FROM jobs WHERE start>=? AND start<?",(start,stop))

    def recovery_lines(self, end):
        if not self.has_recovered:
            return []
        turns = self.settings.summary_boundary == "user_turn"
        if turns and end is not None:
            end = self.db.execute("""SELECT coalesce(max(event_stop),0) FROM leaves
                WHERE id<? AND id NOT IN (SELECT id FROM hidden_units)""",(end,)).fetchone()[0]
        items = []
        units,physical = max(1,self.view_budget//4),self.byte_budget//4
        for event,before,kind,text in self.db.execute("""SELECT r.event,r.before_event,e.kind,substr(e.text,1,321)
                FROM recovered r JOIN events e ON e.id=r.event
                WHERE (? IS NULL OR r.before_event<=?) AND e.id NOT IN (SELECT id FROM hidden_events)
                ORDER BY r.before_event DESC,r.event DESC""",(end,end)):
            excerpt = " ".join(text[:320].splitlines())+("…" if len(text)>320 else "")
            line = f"{event}+1|[Recovered {kind} before event {before}] {excerpt}"
            units -= self.line_cost(line)
            physical -= size(line)+1
            if units < 0 or physical < 0:
                items.append((before,f"{event}+1|[More recovered history before event {before}. Search or zoom by event ID]"))
                break
            items.append((before,line))
        return items

    def event(self, i):
        with self.lock:
            row = self.db.execute("SELECT * FROM events WHERE id=?", (i,)).fetchone()
            if row is None:
                raise ValueError("No such message")
            return dict(row)

    def record_raw(self, source, payload):
        with self.lock, self.db:
            self.db.execute("INSERT OR IGNORE INTO raw_activity VALUES (?,?)",(source,encoded(payload)))

    def node(self, start, n):
        row = self.db.execute("SELECT text FROM nodes WHERE start=? AND n=?", (start, n)).fetchone()
        return row[0] if row else None

    def parts(self):
        return [tuple(r) for r in self.db.execute("SELECT start,n FROM view ORDER BY start")]

    def view_rows(self, table, end, raw):
        event_raw = raw and self.settings.summary_boundary == "event"
        source = "coalesce(c.text,e.kind||': '||e.text)" if event_raw else "c.text"
        join = "LEFT JOIN events e ON v.n=1 AND e.id=v.start AND c.text IS NULL" if event_raw else ""
        return self.db.execute(f"""SELECT v.start,v.n,{source},c.text IS NULL FROM {table} v
            LEFT JOIN nodes c ON c.start=v.start AND c.n=v.n {join}
            WHERE ? IS NULL OR v.start<? ORDER BY v.start""",(end,end)).fetchall()

    def lines(self, end=None, ids=True, raw=None, *, summary=False, rows=None):
        with self.lock:
            raw = self.settings.compression_policy == "on_demand" if raw is None else raw
            out = []
            # Bulk-read complete view parts. Only a part crossing the requested
            # prefix boundary needs point lookups while descending its children.
            table = "summary_view" if summary else "view"
            if rows is None:
                rows = self.view_rows(table,end,raw)
            recovered = self.recovery_lines(end) if ids and not summary else []
            def add(start, n, text=None, fetched=False):
                if end is not None and start >= end:
                    return
                if end is not None and start+n > end:
                    if n > 1:
                        add(start,n//2)
                        add(start+n//2,n//2)
                    return
                if not fetched:
                    text = self.node(start, n)
                if text is None and n == 1 and raw:
                    text = self.leaf_source(start,raw=True)
                if text is None:
                    raise RuntimeError("Summary not ready")
                if recovered:
                    stop = start+n
                    if self.settings.summary_boundary == "user_turn":
                        stop = self.db.execute("SELECT event_stop FROM leaves WHERE id=?",(stop-1,)).fetchone()[0]
                    while recovered and recovered[-1][0] < stop:
                        out.append(recovered.pop()[1])
                out.append((self.address(start,n) if ids else "") + " ".join(text.splitlines()))
            for start,n,text,_ in rows:
                add(start,n,text,fetched=True)
            out.extend(line for _,line in reversed(recovered))
            return out

    def render(self, end=None):
        return "<chat>\n" + "\n".join(self.lines(end)) + "\n</chat>"

    def render_bounded(self, end, byte_limit=None):
        """Reserve every address and label before dividing the remaining space."""
        lines = self.lines(end)
        ceiling = self.byte_budget if byte_limit is None else min(byte_limit,self.byte_budget)
        unit = self.settings.chunk_limit
        marker = "[excerpt; zoom for full text]"
        parts = [line.split("|",1) for line in lines]
        labels = [address+"|"+marker for address,_ in parts]
        remaining = ceiling-HISTORY_WRAPPER_BYTES-sum(size(label)+1 for label in labels)
        units = self.view_budget-self.framing()-sum(map(self.line_cost,labels))
        if remaining < 0 or units < 0:
            return None
        result = []
        for index,((address,text),label) in enumerate(zip(parts,labels)):
            count = len(lines)-index
            byte_share = remaining//count
            unit_share = units//count
            line = lines[index]
            if size(line)>size(label)+byte_share or self.line_cost(line)>self.line_cost(label)+unit_share:
                length = unit_share+1 if unit=="sentences" else max(0,unit_share-1)
                excerpt = SummaryLimit(unit,length).clip(utf8_prefix(text,byte_share-1))
                line = (label+" "+excerpt).rstrip()
            remaining -= size(line)-size(label)
            units -= self.line_cost(line)-self.line_cost(label)
            result.append(line)
        if self.framing()+sum(map(self.line_cost,result)) > self.view_budget:
            return None
        return "<chat>\n"+"\n".join(result)+"\n</chat>"

    @property
    def view_budget(self):
        return self.settings.history_limit(self.budget)

    @property
    def byte_budget(self):
        return self.view_budget if self.settings.chunk_limit == "bytes" else MAX_HISTORY_BYTES

    def framing(self, unit=None):
        return framing(unit or self.settings.chunk_limit)

    def line_cost(self, text, unit=None):
        unit = unit or self.settings.chunk_limit
        return measure(text,unit)+(0 if unit == "sentences" else 1)

    def view_cost(self, end=None):
        return self.framing()+sum(self.line_cost(line) for line in self.lines(end))

    def snapshot(self, end):
        lines = self.lines(end)
        return "<chat>\n"+"\n".join(lines)+"\n</chat>", self.framing()+sum(map(self.line_cost,lines))

    def fit(self, end=None, limit=None, *, next_message=False, byte_limit=None):
        self.view_totals = None
        total,physical = self._fit("view",end,limit,self.view_budget,self.byte_budget,
                                   next_message=next_message,byte_limit=byte_limit)
        if end is None and self.settings.compression_policy == "eager":
            self.view_totals = self.unit_count(),total,physical
        return total

    def _fit(self, table, end, limit, budget, byte_budget=None, *, next_message=False, byte_limit=None):
        byte_budget = self.byte_budget if byte_budget is None else byte_budget
        event_raw = self.settings.compression_policy == "on_demand" and self.settings.summary_boundary == "event"
        raw = "e.kind||': '||e.text" if event_raw else "NULL"
        join = "LEFT JOIN events e ON v.n=1 AND e.id=v.start AND c.text IS NULL" if event_raw else ""
        rows = self.db.execute(f"""SELECT v.start,v.n,c.text,p.text,{raw} FROM {table} v
            LEFT JOIN nodes c ON c.start=v.start AND c.n=v.n
            LEFT JOIN nodes p ON p.start=v.start AND p.n=v.n*2
            {join}
            WHERE ? IS NULL OR v.start+v.n<=? ORDER BY v.start""",(end,end)).fetchall()
        parts = [(start,n) for start,n,_,_,_ in rows]
        nodes = {}
        raw_leaves = {}
        for start,n,current,parent,raw_text in rows:
            nodes[(start,n)] = current
            nodes[(start,n*2)] = parent
            if raw_text is not None:
                raw_leaves[start] = raw_text
        def node(start, n):
            key = (start,n)
            # A merge may expose a higher ancestor not present in the initial
            # join. Cache its lookup, including absence, only for this fit call.
            if key not in nodes:
                nodes[key] = self.node(start,n)
            return nodes[key]
        def cost(part):
            start, n = part
            text = node(start, n)
            if text is None and n == 1 and self.settings.compression_policy == "on_demand":
                text = raw_leaves[start] if start in raw_leaves else self.leaf_source(start,raw=True)
            line = self.address(start,n) + (" ".join(text.splitlines()) if text is not None else "(waiting)")
            return self.line_cost(line),size(line)+1
        costs = {part:cost(part) for part in parts}
        total = self.framing()+sum(value[0] for value in costs.values())
        byte_total = HISTORY_WRAPPER_BYTES+sum(value[1] for value in costs.values())
        if table == "view" and self.has_recovered:
            for _,line in self.recovery_lines(end):
                total += self.line_cost(line)
                byte_total += size(line)+1
        before,byte_before = total,byte_total
        T = self.unit_count() if end is None else end
        explicit = limit is not None
        if limit is None:
            limit = self.compression_target(total,budget,table+"_target",minimum=self.framing())
        if byte_limit is None:
            byte_limit = self.compression_target(byte_total,byte_budget,table+"_byte_target") if self.settings.chunk_limit != "bytes" else limit
        if not explicit and not next_message and total <= budget and byte_total <= byte_budget:
            return total,byte_total
        frontier = MergeFrontier(parts,T,lambda start,n:node(start,2*n) is not None)
        changed = False
        while total > limit or byte_total > byte_limit:
            pair = frontier.take()
            if pair is None:
                break
            j,k,start,n = pair
            up = (start,2*n)
            parent,left,right = cost(up),costs[(start,n)],costs[(start+n,n)]
            total += parent[0]-left[0]-right[0]
            byte_total += parent[1]-left[1]-right[1]
            costs[up] = parent
            frontier.merge(j,k,up)
            changed = True
        # A background completion must save a whole batch (or a full budget
        # during a large import). Message boundaries may publish partial progress.
        publish = explicit or next_message or (
            (before <= budget or total <= max(budget//2,before-budget)) and
            (byte_before <= byte_budget or byte_total <= max(byte_budget//2,byte_before-byte_budget)))
        if changed and not publish:
            return before,byte_before
        if changed:
            original = dict(parts)
            merged = dict(part for part in frontier.parts if part is not None)
            removed = [(start,) for start,n in parts if merged.get(start) != n]
            replacements = [(start,n) for start,n in merged.items() if original.get(start) != n]
            self.db.executemany(f"DELETE FROM {table} WHERE start=?",removed)
            self.db.executemany(f"INSERT INTO {table} VALUES (?,?)",replacements)
        if total <= limit:
            self.db.execute("DELETE FROM meta WHERE key=?",(table+"_target",))
        if byte_total <= byte_limit:
            self.db.execute("DELETE FROM meta WHERE key=?",(table+"_byte_target",))
        if changed and table == "view":
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('view_epoch',?)",(str(self.view_epoch()+1),))
        return total,byte_total

    def view_epoch(self):
        row = self.db.execute("SELECT value FROM meta WHERE key='view_epoch'").fetchone()
        return int(row[0]) if row else 0

    def cache_head(self, key, text, split, *, frontier=None, epoch=None):
        """Persist the chosen message boundary as well as the view it splits."""
        with self.lock, self.db:
            row = self.db.execute("SELECT value FROM meta WHERE key=?",(key,)).fetchone()
            saved = json.loads(row[0]) if row else {}
            head = sticky_head(saved.get("head") if saved.get("split") == split else None,text,split)
            state = {"head":head,"split":split}
            if frontier is not None:
                current_epoch = self.view_epoch()
                if epoch is not None and epoch != current_epoch:
                    return head
                epoch = current_epoch
                if saved.get("epoch") == epoch and saved.get("split") == split and frontier < saved.get("frontier",0):
                    return head
                state.update(frontier=frontier,epoch=epoch)
            if state != saved:
                self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)",(key,encoded(state)))
            return head

    def compression_target(self, total, budget, key, trigger=1, minimum=HISTORY_WRAPPER_BYTES):
        row = self.db.execute("SELECT value FROM meta WHERE key=?",(key,)).fetchone()
        if row or total > budget*trigger:
            target = min(int(row[0]),max(minimum,budget//2)) if row else max(minimum,budget//2)
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)",(key,str(target)))
            return target
        return budget

    def summary_lines(self, end, raw=False):
        """Smaller context in the selected unit, resynchronized with main-view merges."""
        with self.lock, self.db:
            epoch = self.view_epoch()
            row = self.db.execute("SELECT value FROM meta WHERE key='summary_epoch'").fetchone()
            if row is None or int(row[0]) != epoch:
                self.db.execute("DELETE FROM summary_view")
                self.db.execute("INSERT INTO summary_view SELECT * FROM view")
                self.db.execute("DELETE FROM meta WHERE key IN ('summary_view_target','summary_view_byte_target')")
                self.db.execute("INSERT OR REPLACE INTO meta VALUES ('summary_epoch',?)",(str(epoch),))
                # A new main batch establishes a fresh smaller summarizer view.
                limit = max(self.framing(),min(self.settings.history_limit(32000),self.view_budget//4)//2)
                self.db.execute("INSERT OR REPLACE INTO meta VALUES ('summary_view_target',?)",(str(limit),))
            else:
                stop = self.db.execute("SELECT coalesce(max(start+n),0) FROM summary_view").fetchone()[0]
                self.db.execute("INSERT INTO summary_view SELECT * FROM view WHERE start>=?",(stop,))
                limit = None
            budget = max(2*self.framing(),min(self.settings.history_limit(32000),self.view_budget//4))
            byte_budget = min(MAX_HISTORY_BYTES//4,max(30,self.byte_budget//4))
            if not raw:
                # Immutable leaf summaries let this cursor advance once per leaf,
                # including when out-of-order completions fill a preceding gap.
                if self.summary_completed_end is None or self.summary_completed_end < end and (
                        self.node(self.summary_completed_end,1) is not None or self.db.execute(
                            "SELECT 1 FROM hidden_units WHERE id=?",(self.summary_completed_end,)).fetchone()):
                    table = "events" if self.settings.summary_boundary == "event" else "leaves"
                    ordinary = "AND e.id NOT IN (SELECT event FROM recovered)" if table == "events" else ""
                    gap = self.db.execute(f"""SELECT e.id FROM {table} e
                        LEFT JOIN nodes n ON n.start=e.id AND n.n=1
                        LEFT JOIN hidden_units h ON h.id=e.id
                        WHERE e.id>=? AND n.start IS NULL AND h.id IS NULL {ordinary} ORDER BY e.id LIMIT 1""",
                        (self.summary_completed_end or 0,)).fetchone()
                    self.summary_completed_end = gap[0] if gap else self.unit_count()
                end = min(end,self.summary_completed_end)
            self._fit("summary_view",end,limit,budget,byte_budget)
            lines = self.lines(end,ids=False,raw=raw,summary=True)
            # A partial historical boundary can descend into finer children;
            # optional raw leaves can also dwarf the smaller context budget.
            # Keep a complete prefix of lines, never half a source or a gap.
            kept,total,byte_total = [],self.framing(),HISTORY_WRAPPER_BYTES
            for line in lines:
                total += self.line_cost(line)
                byte_total += size(line)+1
                if total > budget or byte_total > byte_budget:
                    break
                kept.append(line)
            return kept

    def require(self, start, n):
        """Queue only a requested node's missing dependency subtree; caller holds lock."""
        if self.node(start,n) is not None:
            return
        if self.db.execute("SELECT 1 FROM jobs WHERE start=? AND n=?",(start,n)).fetchone():
            return
        if n > 1:
            self.require(start,n//2)
            self.require(start+n//2,n//2)
        self.db.execute("INSERT OR IGNORE INTO jobs VALUES (?,?)",(start,n))

    def prepare(self, end, *, next_message=False, request_bytes=None):
        """Predict the smallest older prefix of work needed for compression headroom."""
        with self.lock, self.db:
            self.history_end = end
            if self.settings.compression_policy == "eager":
                if request_bytes is not None:
                    return self.fit(end,self.view_budget,byte_limit=request_bytes)
                return self.fit(next_message=next_message)
            # Demand mode retains its raw-history headroom policy. Sawtooth
            # batches apply to the summary-only eager view.
            target = max(self.framing(),int(self.view_budget*self.settings.compression_trigger))
            self.fit(end,target,byte_limit=request_bytes)
            byte_budget = self.byte_budget if request_bytes is None else min(request_bytes,self.byte_budget)
            unit = self.settings.chunk_limit
            rows = self.view_rows("view",end,True)
            lines = self.lines(end,raw=True,rows=rows)
            view_cost,byte_cost = self.framing(),HISTORY_WRAPPER_BYTES
            for line in lines:
                view_cost += self.line_cost(line)
                byte_cost += size(line)+1
            total = view_cost
            if byte_cost > byte_budget:
                unit = "bytes"
                target = max(HISTORY_WRAPPER_BYTES,int(byte_budget*self.settings.compression_trigger))
                total = byte_cost
            if total <= target:
                return view_cost
            key = (end,self.view_budget,byte_budget,unit,self.settings.compression_trigger)
            if self.plan_key == key and self.db.execute("SELECT 1 FROM jobs LIMIT 1").fetchone():
                return view_cost
            self.plan_key = key
            complete = [(start,n,text,missing) for start,n,text,missing in rows if start+n <= end]
            parts = [(start,n) for start,n,_,_ in complete]
            missing_sources = {}
            costs = {}
            pending = set(tuple(r) for r in self.db.execute("SELECT start,n FROM jobs"))
            limit = self.settings.summary_limit
            def address_cost(part):
                return measure(self.address(*part),unit)+(0 if unit == "sentences" else 1)
            def text_cost(part,text):
                return self.line_cost(self.address(*part)+" ".join(text.splitlines()),unit)
            reservation = limit.target if unit == self.settings.chunk_limit else limit.output_bytes
            def estimate(part):
                return reservation+(0 if unit == "sentences" else address_cost(part))
            for start,n,text,missing in complete:
                if text is None:
                    text = self.leaf_source(start,raw=True)
                costs[(start,n)] = text_cost((start,n),text)
                if n == 1 and missing:
                    missing_sources[(start,n)] = text
            # Pay for older leaves before merging. Account for queued work so a
            # notification does not keep scheduling unnecessary newer summaries.
            for part in parts:
                if total <= target:
                    break
                if part not in missing_sources:
                    continue
                source = missing_sources[part]
                if self.settings.summary_boundary != "event" or source.startswith(("tool: ","echo: ")):
                    source = self.summary_source(part[0])
                source_cost = text_cost(part,source)
                projected = source_cost if limit.can_copy(source) else estimate(part)
                if projected < costs[part] or part in pending:
                    self.require(*part)
                    total += projected-costs[part]
                    costs[part] = projected
            # Plan binary carries only as far as needed. Actual replacements use
            # committed summaries and publish at the next native turn boundary.
            def projected_merge(start,n):
                parent = (start,2*n)
                child_text = sum(costs[p]-(0 if unit == "sentences" else address_cost(p)) for p in ((start,n),(start+n,n)))
                if unit != "sentences":
                    child_text += 1
                parent_cost = min(reservation,child_text)+(0 if unit == "sentences" else address_cost(parent))
                return costs[(start,n)]+costs[(start+n,n)]-parent_cost,parent_cost
            # Zero-saving carries can expose a larger, compressible sentence range.
            frontier = MergeFrontier(parts,end,lambda start,n:projected_merge(start,n)[0] >= 0)
            while total > target:
                pair = frontier.take()
                if pair is None:
                    break
                j,k,start,n = pair
                parent = (start,2*n)
                saving,parent_cost = projected_merge(start,n)
                self.require(*parent)
                total -= saving
                costs[parent] = parent_cost
                frontier.merge(j,k,parent)
            if (view_cost > self.view_budget or byte_cost > byte_budget) and not self.db.execute(
                    "SELECT 1 FROM jobs WHERE start+n<=? LIMIT 1",(end,)).fetchone():
                for start,n in missing_sources:
                    if not limit.can_copy(self.summary_source(start)):
                        self.require(start,1)
                        break
            return view_cost

    def fit_completion(self, start, n, text):
        totals = self.view_totals
        if not totals or totals[0] != self.unit_count():
            return self.fit()
        count,total,physical = totals
        if n == 1 and self.db.execute("SELECT 1 FROM view WHERE start=? AND n=1",(start,)).fetchone():
            # Until a leaf commits, fitting charges its address and a waiting placeholder.
            address = self.address(start,1)
            line = address+" ".join(text.splitlines())
            total += self.line_cost(line)-self.line_cost(address+"(waiting)")
            physical += size(line)-size(address+"(waiting)")
        self.view_totals = count,total,physical
        if total > self.view_budget or physical > self.byte_budget:
            # No eager reader can use this backlog until its missing leaves commit.
            if not self.db.execute("SELECT 1 FROM jobs WHERE n=1 LIMIT 1").fetchone():
                return self.fit()

    def save_node(self, start, n, text, metrics):
        with self.lock:
            try:
                self._save_node(start,n,text,metrics)
            except BaseException:
                self.view_totals = None
                raise

    def _save_node(self, start, n, text, metrics):
        with self.db:
            if n > 1 and not metrics.get("fallback"):
                children = self.db.execute("SELECT metrics FROM nodes WHERE n=? AND start IN (?,?)",
                                           (n//2,start,start+n//2))
                if any(json.loads(row[0]).get("fallback") for row in children):
                    metrics = dict(metrics,fallback="partial_child")
                    address = self.address(start,n).rstrip("|")
                    text = self.settings.summary_limit.fallback(text,address,partial=True)
            inserted = self.db.execute("INSERT OR IGNORE INTO nodes VALUES (?,?,?,?)", (start,n,text,encoded(metrics))).rowcount
            self.db.execute("DELETE FROM jobs WHERE start=? AND n=?",(start,n))
            if not inserted:
                return
            parent = start-start%(2*n)
            eager = self.settings.compression_policy == "eager"
            if eager and self.node(parent,n) is not None and self.node(parent+n,n) is not None and self.node(parent,2*n) is None and not self.db.execute(
                    "SELECT 1 FROM hidden_units WHERE id>=? AND id<?",(parent,parent+2*n)).fetchone():
                self.db.execute("INSERT OR IGNORE INTO jobs VALUES (?,?)",(parent,2*n))
            if eager:
                self.fit_completion(start,n,text)
            elif self.history_end is not None and not self.db.execute(
                    "SELECT 1 FROM jobs WHERE start+n<=? LIMIT 1",(self.history_end,)).fetchone():
                self.prepare(self.history_end)

    def record_attempt(self, start, n, metrics):
        with self.lock, self.db:
            self.db.execute("INSERT INTO attempts(start,n,date,metrics) VALUES (?,?,?,?)",
                            (start,n,time.time(),encoded(metrics)))

    def ready_job(self, kind=None, skip=(), *, end=None):
        with self.lock:
            return next(self.iter_ready_jobs(kind,skip,end),None)

    def ready_jobs(self, kind=None, skip=()):
        with self.lock:
            return list(self.iter_ready_jobs(kind,skip))

    def iter_ready_jobs(self, kind, skip, end=None):
        live_only = end is not None
        end = self.unit_count() if end is None else end
        if kind != "parent":
            if self.settings.summary_boundary == "event":
                table,source,role = "events","e.kind||': '||e.text","e.kind"
            else:
                table,source,role = "leaves","e.source","'turn'"
            for start,text,job_role in self.db.execute(f"""SELECT j.start,{source},{role} FROM jobs j
                JOIN {table} e ON e.id=j.start WHERE j.n=1 AND j.start<?
                    AND (NOT ? OR j.start NOT IN (SELECT id FROM hidden_units)) ORDER BY j.start""",(end,live_only)):
                if (start,1) not in skip:
                    yield start,1,text,job_role
        if kind != "leaf":
            for start,n,a,b in self.db.execute("""SELECT j.start,j.n,a.text,b.text FROM jobs j
                JOIN nodes a ON a.start=j.start AND a.n=j.n/2
                JOIN nodes b ON b.start=j.start+j.n/2 AND b.n=j.n/2
                WHERE j.n>1 AND j.start+j.n<=? AND (NOT ? OR NOT EXISTS (
                    SELECT 1 FROM hidden_units WHERE id>=j.start AND id<j.start+j.n))
                ORDER BY j.start+j.n,j.n""",(end,live_only)):
                if (start,n) not in skip:
                    yield start,n,a+"\n"+b,None

    def zoom(self, i, n, offset=0, limit=30000):
        with self.lock:
            if self.settings.summary_boundary == "user_turn" and n != 1:
                raise ValueError("Original events use n=1; open summary ranges with unit=leaf")
            require_aligned_range(i,n,self.total,"Require aligned id+n, n a power of two, within the log")
            if n == 1:
                event = self.event(i)
                text = event["text"]
                if type(offset) is not int or offset < 0 or offset > len(text):
                    raise ValueError("Invalid character offset")
                stop = min(len(text), offset+limit)
                return {"id": i, "kind": event["kind"], "text": text[offset:stop], "retired":self.retired(i),
                        "offset": offset, "next_offset": stop if stop < len(text) else None,
                        "total_characters": len(text)}
            return self.zoom_children(i,n)

    def retired(self, event):
        return self.db.execute("SELECT 1 FROM hidden_events WHERE id=?",(event,)).fetchone() is not None

    def zoom_children(self, i, n):
        children = []
        for start in (i,i+n//2):
            text = self.node(start,n//2)
            if text is None:
                raise ValueError("Children not summarized yet")
            hidden = self.db.execute("SELECT 1 FROM hidden_units WHERE id>=? AND id<? LIMIT 1",
                                     (start,start+n//2)).fetchone()
            child = {"id":start,"n":n//2,"text":text,"retired":bool(hidden)}
            if self.settings.summary_boundary == "user_turn":
                child["unit"] = "leaf"
            children.append(child)
        return {"children":children}

    def zoom_leaf(self, i, n, offset=0, limit=128):
        with self.lock:
            require_aligned_range(i,n,self.unit_count(),"Require an aligned leaf id+n within the summary tree")
            if self.settings.summary_boundary == "event":
                return self.zoom(i,n,offset)
            if n > 1:
                return self.zoom_children(i,n)
            leaf = self.db.execute("SELECT * FROM leaves WHERE id=?",(i,)).fetchone()
            count = leaf["event_stop"]-leaf["event_start"]
            if type(offset) is not int or offset < 0 or offset > count:
                raise ValueError("Invalid event-reference offset")
            events = []
            for event in self.db.execute("SELECT id,kind,length(text) AS length FROM events WHERE id>=? AND id<? ORDER BY id LIMIT ?",(leaf["event_start"]+offset,leaf["event_stop"],limit)):
                events.append({"id":event["id"],"kind":event["kind"],"unit":"event","retired":self.retired(event["id"]),
                               "offset":leaf["start_offset"] if event["id"] == leaf["event_start"] else 0,
                               "end_offset":leaf["stop_offset"] if event["id"] == leaf["event_stop"]-1 else event["length"]})
            stop = offset+len(events)
            hidden = self.db.execute("SELECT 1 FROM hidden_units WHERE id=?",(i,)).fetchone()
            return {"id":i,"n":1,"unit":"leaf","text":self.node(i,1),"events":events,"retired":bool(hidden),
                    "offset":offset,"next_offset":stop if stop < count else None,"total_events":count}

    def search(self, query, after=-1, limit=20, *, include_retired=False):
        # Literal substring search remains exact and works without optional SQLite FTS.
        with self.lock:
            return [dict(r,retired=bool(r["retired"])) for r in self.db.execute(
                "SELECT e.id,kind,h.id IS NOT NULL AS retired,substr(text,max(1,instr(lower(text),lower(?))-80),240) AS excerpt "
                "FROM events e LEFT JOIN hidden_events h ON h.id=e.id WHERE e.id>? AND (? OR h.id IS NULL) "
                "AND instr(lower(text),lower(?))>0 ORDER BY e.id LIMIT ?", (query,after,include_retired,query,limit))]

    def rebuild_live_view(self):
        self.view_totals = None
        self.plan_key = None
        self.summary_completed_end = None
        # Preserve immutable addresses. Turn chunks touching a retired event
        # and their suffix are resealed with new IDs from the surviving events.
        if self.settings.summary_boundary == "event":
            self.db.execute("INSERT OR IGNORE INTO hidden_units SELECT id FROM hidden_events")
        else:
            cut = self.db.execute("""SELECT min(l.id) FROM leaves l WHERE l.id NOT IN (SELECT id FROM hidden_units)
                AND EXISTS (SELECT 1 FROM hidden_events WHERE id>=l.event_start AND id<l.event_stop)""").fetchone()[0]
            if cut is not None:
                self.db.execute("""INSERT OR IGNORE INTO hidden_units SELECT id FROM leaves WHERE id>(
                    SELECT coalesce(max(l.id),-1) FROM leaves l JOIN events e ON e.id=l.event_stop-1
                    WHERE l.id NOT IN (SELECT id FROM hidden_units) AND l.stop_offset=length(e.text) AND l.id<?)""",(cut,))
        hidden = [row[0] for row in self.db.execute("SELECT id FROM hidden_units ORDER BY id")]
        if not hidden:
            return

        def survivors(start, n):
            index = bisect_left(hidden,start)
            if index == len(hidden) or hidden[index] >= start+n:
                yield start,n
            elif n > 1 and (index+n > len(hidden) or hidden[index+n-1] != start+n-1):
                yield from survivors(start,n//2)
                yield from survivors(start+n//2,n//2)

        existing = self.parts()
        surviving = [part for start,n in existing for part in survivors(start,n)]
        if existing == surviving:
            return
        self.db.execute("DELETE FROM view")
        self.db.executemany("INSERT INTO view VALUES (?,?)",surviving)
        self.db.execute("DELETE FROM jobs WHERE EXISTS (SELECT 1 FROM hidden_units WHERE id>=jobs.start AND id<jobs.start+jobs.n)")
        self.db.execute("DELETE FROM meta WHERE key IN ('view_target','view_byte_target','summary_view_target',"
                        "'summary_view_byte_target','main_cache_head','summary_cache_head','active_start')")
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('view_epoch',?)",(str(self.view_epoch()+1),))

    def observe_tool(self, home, session, call_id, kind, payload):
        with self.lock:
            if kind == "tool":
                self.sync_hermes(home,session)
            batch = TranscriptImport(self)
            invocation = batch.latest(call_id)
            if kind != "tool" and (not invocation or invocation["result_row"] is not None):
                # Some terminal outcomes arrive without a pre-tool callback.
                self.sync_hermes(home,session)
                batch = TranscriptImport(self)
                invocation = batch.latest(call_id)
            with self.db:
                if kind == "tool":
                    if not invocation or invocation["result_row"] is not None:
                        batch.call(f"call-hook:{batch.pending}",call_id,None,payload,None)
                elif not invocation:
                    batch.append(f"result-hook:{batch.pending}",kind,visible(payload),payload)
                elif invocation["result_row"] is None:
                    batch.result(invocation,kind,payload,None)
            batch.publish()

    @retry_snapshot
    def sync_hermes(self, home, session, before_row=None):
        if not (Path(home)/"state.db").exists():
            return
        with self.lock:
            batch = TranscriptImport(self)
            with self.db, transcript_reader()(home,session) as transcript:
                batch.sync(transcript,before_row)
            batch.publish()
