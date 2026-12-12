"""Read one consistent Hermes transcript without owning its writer."""
import json
import sqlite3
from contextlib import closing, contextmanager
from functools import wraps
from pathlib import Path


class TranscriptChanged(RuntimeError):
    pass


def retry_snapshot(read):
    # A read-only Hermes handle can observe a write to an unrelated session.
    # Retry the entire read after its archive transaction has rolled back.
    @wraps(read)
    def checked(*args,**kwargs):
        for attempt in range(3):
            try:
                return read(*args,**kwargs)
            except TranscriptChanged:
                if attempt == 2:
                    raise
    return checked


def transcript_reader():
    try:
        import persistence_assembly
    except ModuleNotFoundError as exc:
        if exc.name != "persistence_assembly":
            raise
        from hermes_state import SessionDB
        if not callable(getattr(SessionDB,"_decode_content",None)):
            raise RuntimeError("Hermes lacks a supported transcript reader")
        return legacy_reader
    from persistence.conversation.messages import TranscriptRead, TranscriptRow, TranscriptView
    if not all(callable(fn) for fn in (persistence_assembly.open_persistence_reader,
                                      TranscriptRead,TranscriptRow.as_wire_row)) or not hasattr(TranscriptView,"ALL"):
        raise RuntimeError("Hermes lacks a supported read-only transcript interface")
    return native_reader


class NativeTranscript:
    def __init__(self, reader, session):
        self.messages = reader.messages
        self.session = session
        record = reader.sessions.get(session)
        self.rewind_count = record.rewind_count if record else None

    def admission(self, row_id):
        if row_id is None:
            return self.messages.latest_row_id(self.session,role="user",require_text=False)
        return row_id if self.messages.message_role(self.session,row_id) == "user" else None

    def rows(self, after=0, before=None):
        from persistence.conversation.messages import TranscriptRead, TranscriptView
        while before is None or after+1 < before:
            limit = 256 if before is None else min(256,before-after-1)
            request = TranscriptRead(view=TranscriptView.ALL,after_id=after,limit=limit)
            page = self.messages.read_transcript(self.session,request)
            for row in page:
                if before is not None and row.id >= before:
                    return
                yield row.as_wire_row()
                after = row.id
            if len(page) < request.limit:
                return


@contextmanager
def native_reader(home, session):
    from persistence_assembly import open_persistence_reader
    with open_persistence_reader(Path(home),record_init_error=False) as reader:
        with reader.messages.read_snapshot() as consistent:
            yield NativeTranscript(reader,session)
            if not consistent():
                raise TranscriptChanged("Hermes transcript changed while reading. Retry the turn.")


class LegacyTranscript:
    def __init__(self, db, session):
        self.db, self.session = db, session
        self.active = any(r[1]=="active" for r in db.execute("PRAGMA table_info(messages)"))
        self.rewind_count = None
        if any(r[1]=="rewind_count" for r in db.execute("PRAGMA table_info(sessions)")):
            row = db.execute("SELECT rewind_count FROM sessions WHERE id=?",(session,)).fetchone()
            if row:
                self.rewind_count = row[0] or 0

    def admission(self, row_id):
        active = "AND active=1" if self.active else ""
        row = self.db.execute(f"""SELECT id FROM messages WHERE session_id=? AND role='user' {active}
            AND (? IS NULL OR id=?) ORDER BY id DESC LIMIT 1""",(self.session,row_id,row_id)).fetchone()
        return row[0] if row else None

    def rows(self, after=0, before=None):
        from hermes_state import SessionDB
        for record in self.db.execute("""SELECT * FROM messages WHERE session_id=? AND id>?
                AND (? IS NULL OR id<?) ORDER BY id""",(self.session,after,before,before)):
            row = dict(record)
            row["content"] = SessionDB._decode_content(row["content"])
            yield row


@contextmanager
def legacy_reader(home, session):
    path = Path(home)/"state.db"
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        yield LegacyTranscript(db,session)


@retry_snapshot
def admission_row(home, session, row_id):
    with transcript_reader()(home,session) as source:
        admitted = source.admission(row_id)
        if not admitted:
            raise RuntimeError("Hermes did not persist the admitted user message")
        return admitted


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def visible(content):
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content,dict) and content.get("_multimodal") and isinstance(content.get("content"),list):
        summary = content.get("text_summary")
        return summary if isinstance(summary,str) and summary else visible(content["content"])
    if isinstance(content, list):
        return "\n".join(p.get("text", "") if p.get("type") in ("text", "input_text")
                         else f"[attachment: {p.get('type', 'unknown')}]" for p in content if isinstance(p, dict))
    return encoded(content)


def decoded(value):
    if isinstance(value,str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def queued_prompt(row):
    metadata = decoded(row.get("display_metadata"))
    return row["role"] == "user" and isinstance(metadata,dict) and metadata.get("_queued_prompt") == 1


def tool_calls(row):
    calls = decoded(row.get("tool_calls"))
    if not calls:
        return
    uids = decoded(row.get("tool_call_uids"))
    for index,call in enumerate(calls if isinstance(calls,list) else [calls]):
        call_id = (call.get("call_id") or call.get("id")) if isinstance(call,dict) else None
        if not isinstance(call_id,str) or not call_id:
            call_id = None
        uid = uids.get(call_id) if isinstance(uids,dict) else None
        payload = call["function"] if call_id and isinstance(call.get("function"),dict) else call
        yield f"call-row:{row['id']}:{index}",call_id,uid,payload


class TranscriptImport:
    """Stage hook activity and transcript rows under the same archive transaction."""

    def __init__(self, store):
        self.store, self.db = store, store.db
        self.pending = store.count()
        self.unplaced = self.pending
        self.rewound = False
        self.legacy = False

    def append(self, source, kind, text, payload, date=None):
        event = self.store.append_event(self.pending,source,kind,text,payload,date)
        self.pending += event == self.pending
        return event

    def publish(self):
        if self.pending != self.store.total:
            self.store.total = self.pending
            self.store.message_boundary()

    def latest(self, call_id):
        return self.db.execute("""SELECT * FROM invocations WHERE call_id=?
            AND event NOT IN (SELECT id FROM hidden_events) ORDER BY event DESC LIMIT 1""",(call_id,)).fetchone()

    def legacy_event(self, prefix, call_id):
        if self.legacy and call_id:
            row = self.db.execute("SELECT id FROM events WHERE source=?",(prefix+call_id,)).fetchone()
            if row and not self.store.retired(row[0]):
                return row[0]
        return None

    def call(self, source, call_id, uid, payload, row_id, date=None):
        current = self.latest(call_id) if call_id else None
        if current and current["call_row"] is None and row_id is not None:
            self.db.execute("UPDATE invocations SET call_row=?,uid=? WHERE event=?",(row_id,uid,current["event"]))
            return
        # Old archives have at most one pair per provider ID. Bind it only once.
        event = self.legacy_event("call:",call_id) if not current else None
        result = self.legacy_event("result:",call_id) if event is not None else None
        if event is None:
            event = self.append(source,"tool",encoded(payload),payload,date)
        if call_id:
            self.db.execute("INSERT INTO invocations(event,call_id,uid,call_row,result_event) VALUES (?,?,?,?,?)",
                            (event,call_id,uid,row_id,result))

    def result(self, invocation, kind, payload, row_id, date=None):
        event = invocation["result_event"]
        if event is None:
            event = self.append(f"result-for:{invocation['event']}",kind,visible(payload),payload,date)
        self.db.execute("UPDATE invocations SET result_event=?,result_row=? WHERE event=?",
                        (event,row_id,invocation["event"]))

    def mirror(self, row):
        row_id,role,content,date = row["id"],row["role"],row["content"],row["timestamp"]
        if role in ("user","assistant") and (text := visible(content)):
            source = f"row:{row_id}"
            raw = self.db.execute("SELECT payload FROM raw_activity WHERE source=?",(source,)).fetchone()
            if role == "user" and self.db.execute("""SELECT 1 FROM events e JOIN hidden_events h ON h.id=e.id
                    WHERE e.source=?""",(source,)).fetchone():
                source = f"accepted:{row_id}"
            event = self.append(source,"user" if role=="user" else "talk",text,json.loads(raw[0]) if raw else content,date)
            if self.legacy and event < self.store.count() and self.unplaced < self.pending:
                self.store.place_recovered(self.unplaced,self.pending,event)
                self.unplaced = self.pending
        for source,call_id,uid,payload in tool_calls(row):
            self.call(source,call_id,uid,payload,row_id,date)
        if role == "tool":
            call_id,uid = row.get("tool_call_id"),row.get("tool_call_uid")
            kind = "work" if row.get("tool_name")=="delegate_task" else "echo"
            invocation = self.db.execute("SELECT * FROM invocations WHERE uid=? AND event NOT IN "
                "(SELECT id FROM hidden_events) ORDER BY event DESC LIMIT 1",(uid,)).fetchone() if uid else None
            if not invocation and isinstance(call_id,str) and call_id:
                invocation = self.latest(call_id)
                if invocation and uid and invocation["uid"] and invocation["uid"] != uid:
                    invocation = None
            if invocation and invocation["result_row"] is None:
                self.result(invocation,kind,content,row_id,date)
            else:
                self.append(f"result-row:{row_id}",kind,visible(content),content,date)

    def retire(self, row):
        row_id = row["id"]
        changed = self.db.total_changes
        sources = [f"row:{row_id}",f"accepted:{row_id}",f"result-row:{row_id}"]
        for source,call_id,_,_ in tool_calls(row):
            sources.append(source)
            if self.legacy and call_id and not self.latest(call_id):
                sources.extend(("call:"+call_id,"result:"+call_id))
        self.db.executemany("INSERT OR IGNORE INTO hidden_events SELECT id FROM events WHERE source=?",
                            ((key,) for key in sources))
        for item in self.db.execute("SELECT event,result_event FROM invocations WHERE call_row=? OR result_row=?",
                                    (row_id,row_id)):
            self.db.executemany("INSERT OR IGNORE INTO hidden_events VALUES (?)",((i,) for i in item if i is not None))
        self.rewound |= self.db.total_changes != changed

    def defer_prompt(self, row):
        if not queued_prompt(row):
            return False
        row_id = row["id"]
        if self.db.execute("SELECT 1 FROM raw_activity WHERE source=?",(f"row:{row_id}",)).fetchone():
            return False
        self.db.execute("INSERT OR IGNORE INTO queued_prompts VALUES (?)",(row_id,))
        self.retire(row)
        return True

    def sync(self, transcript, before_row):
        meta = dict(self.db.execute("SELECT key,value FROM meta WHERE key IN ('cursor','hermes_rewind_count','invocations','queue_checked')"))
        cursor = last = int(meta.get("cursor",0))
        count = transcript.rewind_count
        check_rewinds = count is None or str(count) != meta.get("hermes_rewind_count")
        self.legacy = "invocations" not in meta and cursor > 0
        # A queue drain may change or deactivate a row without a rewind. Only
        # unresolved drafts need another read after the initial archive check.
        for row_id, in self.db.execute("SELECT row_id FROM queued_prompts ORDER BY row_id").fetchall():
            if before_row is not None and row_id >= before_row:
                continue
            row = next(transcript.rows(row_id-1,row_id+1),None)
            if row and row.get("active") != 0:
                if self.defer_prompt(row):
                    continue
                self.mirror(row)
            self.db.execute("DELETE FROM queued_prompts WHERE row_id=?",(row_id,))
        if self.legacy or check_rewinds or "queue_checked" not in meta:
            for row in transcript.rows(before=cursor+1):
                if row.get("active")==0 and not row.get("compacted"):
                    self.retire(row)
                elif not self.defer_prompt(row) and self.legacy:
                    self.mirror(row)
            self.db.execute("INSERT OR IGNORE INTO meta VALUES ('queue_checked','1')")
        if "invocations" not in meta:
            self.db.execute("INSERT INTO meta VALUES ('invocations','1')")
        if check_rewinds and count is not None:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('hermes_rewind_count',?)",(str(count),))
        self.legacy = False
        for row in transcript.rows(cursor,before_row):
            last = row["id"]
            if (row.get("active") != 0 or row.get("compacted")) and not self.defer_prompt(row):
                self.mirror(row)
        if self.rewound:
            self.store.rebuild_live_view()
        if last != cursor:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('cursor',?)",(str(last),))
