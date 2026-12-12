import logging
import heapq
import threading
import time
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path

from . import batch
from .chunks import capped
from .store import VIEW_ACK, require_aligned_range, size

logger = logging.getLogger(__name__)
COMPACT = Path(__file__).with_name("compact.txt").read_text()
TURN_COMPACT = Path(__file__).with_name("compact-turn.txt").read_text()


def input_rejected(exc):
    status = getattr(exc,"status_code",None)
    if status == 413:
        return True
    return status in (400,422) and any(phrase in str(exc).lower() for phrase in (
        "context_length_exceeded","maximum context length","input too long","prompt is too long",
        "too many input tokens","request too large"))


class Worker:
    def __init__(self, store, settings, summarize, *, on_close=None):
        self.store, self.settings, self.summarize = store, settings, summarize
        self.store.configure(settings)
        self.on_close = on_close
        self.changed = threading.Condition()
        self.change_id = 0
        self.stop = threading.Event()
        self.errors = {}
        self.busy = set()
        self.retry_at = {}
        self.snapshots = {}
        self.slots = threading.BoundedSemaphore(settings.summary_concurrency)
        self.claim = threading.Lock()
        self.waiters = 0
        from agent.memory_provider import spawn_context_thread
        leaves = [(f"leaf-{k}","leaf") for k in range(settings.summary_concurrency)]
        if settings.batching == "auto":
            lanes = [(f"batch-{k}",None) for k in range(settings.summary_concurrency)]
        else:
            lanes = leaves+[(f"parent-{k}","parent") for k in range(settings.merge_lanes)]
        self.running = len(lanes)
        self.threads = [spawn_context_thread(lambda lane=lane,kind=kind:self.run(lane,kind),name="optchat-"+lane)
                        for lane,kind in lanes]
        for thread in self.threads:
            thread.start()

    @property
    def error(self):
        return "; ".join(dict.fromkeys(self.errors.copy().values())) or None

    def notify(self):
        with self.changed:
            self.change_id += 1
            self.changed.notify_all()

    @property
    def prompt(self):
        prompt = TURN_COMPACT if self.settings.summary_boundary == "user_turn" else COMPACT
        return self.settings.summary_limit.prompt(prompt)

    def source(self, source, kind):
        if kind in ("tool","echo"):
            source = capped(source,self.settings.tool_chars)
        return source

    def description(self, start, n, source, kind=None, prepared=False):
        with self.store.lock:
            context = "\n".join(self.store.summary_lines(start))
            epoch = self.store.view_epoch()
        limit = self.settings.summary_limit
        return batch.SummaryJob(f"{start}+{n}",context,source if prepared else self.source(source,kind),limit.output_bytes,
                                "Compress this completed turn chunk" if kind == "turn" else "Compress this message" if n == 1 else "Merge these two lines",
                                limit.unit,limit.target,epoch)

    def build(self, start, n, source, kind=None):
        source = self.source(source,kind)
        limit = self.settings.summary_limit
        if limit.can_copy(source):
            self.store.save_node(start,n,source,{"free":True})
            return
        job = getattr(self,"snapshots",{}).get((start,n)) or self.description(start,n,source,kind,prepared=True)
        try:
            answer = self.compress(start,n,job)
        except Exception as exc:
            if not input_rejected(exc):
                raise
            # Retain the same address and exact original even when the provider rejects
            # the smallest useful request. A deterministic rejection must not stall the queue.
            logger.warning("OptChat %s exceeds the summary model's input limit. Using an excerpt. "
                           "Choose a larger context for auxiliary.optchat_summary.",job.id)
            answer = self.fallback(start,n,source,"input_limit")
        if answer is not None:
            self.store.save_node(start,n,*answer)

    def compress(self, start, n, job, depth=0):
        if self.stop.is_set():
            return None
        try:
            return self.request_summary(start,n,job)
        except Exception as exc:
            if not input_rejected(exc):
                raise
            if job.context:
                return self.compress(start,n,replace(job,context=""),depth)
            if depth >= 8 or size(job.source) <= self.settings.summary_limit.output_bytes:
                raise
            middle = len(job.source)//2
            pieces = []
            for source in (job.source[:middle],job.source[middle:]):
                result = self.compress(start,n,replace(job,source=source,action="Compress this source fragment"),depth+1)
                if result is None:
                    return None
                if result[1].get("fallback"):
                    return self.fallback(start,n,job.source,"partial_split")
                pieces.append(result[0])
            merged = "\n".join(pieces)
            if self.settings.summary_limit.can_copy(merged):
                return merged,{"split":True}
            if size(merged) >= size(job.source):
                raise
            result = self.request_summary(start,n,replace(job,source=merged,action="Merge these two lines"))
            if result is not None:
                return result[0],dict(result[1],split=True)

    def fallback(self, start, n, source, reason):
        label = self.store.address(start,n).rstrip("|")
        return self.settings.summary_limit.fallback(source,label),{"fallback":reason}

    def invoke(self, start, n, fn, *args):
        began = time.monotonic()
        try:
            result = fn(*args)
        except Exception as exc:
            self.store.record_attempt(start,n,{"failed":True,"error_type":type(exc).__name__,
                                              "seconds":time.monotonic()-began,"usage":{"cost_usd":None}})
            raise
        return result,time.monotonic()-began

    def request_summary(self, start, n, job):
        source,context = job.source,job.context
        limit = self.settings.summary_limit
        step = limit.instruction(job.action,source)
        chat = f"<chat>\n{context}\n"
        head = self.store.cache_head("summary_cache_head",chat,self.settings.cache_split,frontier=start,epoch=job.view_epoch)
        if head:
            # Same boundary as the main view: calls share the context's head as a cacheable message.
            messages = [{"role":"system","content":self.prompt},{"role":"user","content":head},
                        {"role":"assistant","content":VIEW_ACK},
                        {"role":"user","content":f"{chat[len(head):]}</chat>\n\n{step}"}]
        else:
            messages = [{"role":"system","content":self.prompt},
                        {"role":"user","content":f"{chat}</chat>\n\n{step}"}]
        base = messages
        tries = []
        for attempt in range(self.settings.summary_tries):
            # Finish an in-flight call, but leave the job queued instead of starting
            # another request during shutdown. Originals and attempts stay durable.
            if self.stop.is_set():
                return
            result,seconds = self.invoke(start,n,self.summarize,messages)
            text = result.text.strip()
            metrics = {"seconds":seconds,"bytes":size(text),
                       "limit_unit":limit.unit,"target_length":limit.target,"length":limit.measure(text),
                       "model":result.model,"provider":result.provider,"usage":asdict(result.usage)}
            self.store.record_attempt(start,n,metrics)
            if not text:
                break
            if limit.fits_bytes(text):
                tries.append(text)
            if limit.accepts(text):
                break
            messages = base+[{"role":"user","content":limit.feedback(text)}]
        if tries:
            best = min(tries,key=lambda text:(limit.measure(text),size(text)))
            line = self.store.address(start,n)+" ".join(best.splitlines())
            if self.store.line_cost(line)+self.store.framing() <= self.store.view_budget:
                return best,{"tries":attempt+1}
            return self.fallback(start,n,source,"history_limit")
        return self.fallback(start,n,source,"byte_ceiling" if text else "empty_response")

    def take_jobs(self, kind, *, collect=False):
        """Claim a resource-bounded batch from one committed snapshot."""
        limit = self.settings.summary_limit
        if self.settings.batching == "off" or not hasattr(self.summarize,"summarize_many"):
            job = self.store.ready_job(kind,self.busy)
            if not job:
                return [],{}
            snapshot = {} if limit.can_copy(self.source(job[2],job[3])) else {job[:2]:self.description(*job)}
            return [job],snapshot
        streams = (self.store.iter_ready_jobs(k,self.busy) for k in ("leaf","parent"))
        ready = heapq.merge(*streams,key=lambda job:(job[0]+job[1],job[1]))
        candidates = []
        # Bound lookahead under the writer lock. Keep the earliest paid job in
        # priority order and stop reading as soon as a free node is found.
        for job in islice(ready,128):
            source = self.source(job[2],job[3])
            if limit.can_copy(source):
                return [job],{}
            candidates.append((job,source))
        if not candidates:
            return [],{}
        if collect:
            return None,{}
        chosen, descriptions = [], []
        input_used,output = batch.input_bytes((),self.prompt),0
        for job,source in candidates:
            remaining = self.settings.batch_output_bytes-output
            if chosen and limit.output_bytes+batch.MIN_ITEM_OVERHEAD_BYTES > remaining:
                break
            if chosen and input_used+size(source) > self.settings.batch_input_bytes:
                continue
            description = self.description(*job)
            item_bytes = batch.output_bytes(description)
            item_input = batch.input_item_bytes(description)+bool(chosen)
            oversized_input = input_used+item_input > self.settings.batch_input_bytes
            if chosen and (oversized_input or item_bytes > remaining):
                if oversized_input and input_used+size(description.context) >= self.settings.batch_input_bytes:
                    break
                continue
            chosen.append(job)
            descriptions.append(description)
            output += item_bytes
            input_used += item_input
            # A single huge job runs as a singleton; batching never truncates it.
            if len(chosen) == 1 and (oversized_input or output > self.settings.batch_output_bytes):
                break
        return chosen,{job[:2]:description for job,description in zip(chosen,descriptions)}

    def build_many(self, jobs):
        if len(jobs) == 1:
            self.build(*jobs[0])
            return
        with self.store.lock:
            descriptions = [getattr(self,"snapshots",{}).get(job[:2]) or self.description(*job) for job in jobs]
        if (batch.input_bytes(descriptions,self.prompt) > self.settings.batch_input_bytes
            or sum(map(batch.output_bytes,descriptions)) > self.settings.batch_output_bytes):
            middle = len(jobs)//2
            self.build_many(jobs[:middle])
            if not self.stop.is_set():
                self.build_many(jobs[middle:])
            return
        try:
            result,seconds = self.invoke(*jobs[0][:2],self.summarize.summarize_many,descriptions,self.prompt)
        except Exception as exc:
            if self.stop.is_set():
                return
            # A batch rejected for size or format can be split. Transport,
            # auth, and rate errors go through the ordinary worker backoff.
            if getattr(exc,"status_code",None) not in (400,413,415,422):
                raise
            middle = len(jobs)//2
            self.build_many(jobs[:middle])
            if not self.stop.is_set():
                self.build_many(jobs[middle:])
            return
        texts = batch.results(result.text,{job.id for job in descriptions})
        usage = asdict(result.usage)
        batch_id = f"{descriptions[0].id}:{time.time_ns()}"
        for index,(start,n,_,_) in enumerate(jobs):
            text = texts.get(f"{start}+{n}","")
            # Account for the request once, even when it supplies several nodes.
            accounted = usage if index == 0 else {key:value if key == "cost_status" or value is None else 0
                                                   for key,value in usage.items()}
            self.store.record_attempt(start,n,{"seconds":seconds if index == 0 else 0,
                                      "bytes":size(text),"model":result.model,"provider":result.provider,
                                      "limit_unit":self.settings.chunk_limit,"target_length":self.settings.summary_limit.target,
                                      "length":self.settings.summary_limit.measure(text),
                                      "usage":accounted,"batch_id":batch_id,"batch_items":len(jobs),
                                      "usage_accounted":index == 0})
        unresolved = []
        for job in jobs:
            text = texts.get(f"{job[0]}+{job[1]}")
            if text and self.settings.summary_limit.accepts(text):
                self.store.save_node(job[0],job[1],text,{"batch_id":batch_id})
            else:
                unresolved.append(job)
        # Commit valid siblings first; repair only missing, duplicate or oversized items.
        for job in unresolved:
            if self.stop.is_set():
                break
            self.build(*job)

    def run(self, lane, kind):
        try:
            self.run_jobs(lane,kind)
        finally:
            with self.claim:
                self.running -= 1
                finished = self.running == 0 and self.stop.is_set()
            if finished:
                self.finish_close()

    def run_jobs(self, lane, kind):
        collected = False
        while not self.stop.is_set():
            with self.changed:
                observed = self.change_id
                collect = not collected and not self.waiters and self.settings.batch_wait_seconds > 0
            jobs = []
            retry = None
            try:
                if not self.slots.acquire(timeout=0.1):
                    continue
                try:
                    with self.claim, self.store.lock:
                        now = time.monotonic()
                        for key in [k for k,t in self.retry_at.items() if t <= now]:
                            del self.retry_at[key]
                            self.busy.discard(key)
                        wait = min(1,min(self.retry_at.values(),default=now+1)-now)
                        jobs,snapshots = self.take_jobs(kind,collect=collect)
                        if jobs:
                            self.busy.update(job[:2] for job in jobs)
                            self.snapshots.update(snapshots)
                    if jobs:
                        self.build_many(jobs)
                        self.errors.pop(lane,None)
                finally:
                    self.slots.release()
            except Exception as exc:
                if self.errors.get(lane) != str(exc):
                    logger.error("OptChat summary failed; originals retained: %s", exc)
                self.errors[lane] = str(exc)
                self.notify()
                status = getattr(exc,"status_code",None)
                outage = isinstance(exc,(TimeoutError,ConnectionError)) or status == 429 or (isinstance(status,int) and status >= 500)
                if jobs and not outage:
                    retry = time.monotonic()+self.settings.retry_seconds
                else:
                    self.stop.wait(self.settings.retry_seconds)
                continue
            finally:
                if jobs:
                    with self.claim:
                        for job in jobs:
                            if retry is None:
                                self.busy.discard(job[:2])
                            else:
                                self.retry_at[job[:2]] = retry
                            self.snapshots.pop(job[:2],None)
                    self.notify()
            collected = jobs is None
            with self.changed:
                if collected:
                    self.changed.wait_for(lambda:self.waiters or self.stop.is_set(),self.settings.batch_wait_seconds)
                elif not jobs:
                    self.changed.wait_for(lambda:self.change_id != observed or self.stop.is_set(),wait)

    def settle(self, end):
        self.store.seal(end)
        end = self.store.unit_end(end)
        self.store.prepare(end,next_message=True)
        return self.wait_for_view(end)

    def wait_for_view(self, end, request_bytes=None):
        with self.changed:
            self.waiters += 1
            self.notify()
        try:
            return self.await_view(end,request_bytes)
        finally:
            with self.changed:
                self.waiters -= 1

    def await_view(self, end, request_bytes=None):
        deadline = time.monotonic()+self.settings.settle_seconds
        store = self.store
        eager = self.settings.compression_policy == "eager"
        ceiling = store.byte_budget if request_bytes is None else min(request_bytes,store.byte_budget)
        next_check = 0
        while True:
            if self.stop.is_set():
                raise RuntimeError("OptChat is shutting down")
            with self.changed:
                observed = self.change_id
            with store.lock, store.db:
                # A queued live leaf prevents an eager snapshot. Avoid reading the
                # entire backlog for every wakeup while those leaves are still missing.
                pending = eager and store.db.execute("""SELECT 1 FROM jobs WHERE n=1 AND start<?
                    AND start NOT IN (SELECT id FROM hidden_units) LIMIT 1""",(end,)).fetchone()
                if not pending and time.monotonic() < next_check:
                    pending = store.db.execute("SELECT 1 FROM jobs WHERE start+n<=? LIMIT 1",(end,)).fetchone()
                if not pending:
                    if request_bytes is not None or (not eager and next_check):
                        store.prepare(end,request_bytes=request_bytes)
                    view,total = store.snapshot(end)
                    if total <= store.view_budget and size(view) <= ceiling:
                        return view
                    if store.ready_job(end=end) is None:
                        if eager and request_bytes is None:
                            store.prepare(end,next_message=True)
                            view,total = store.snapshot(end)
                            if total <= store.view_budget and size(view) <= ceiling:
                                return view
                        recovered = store.render_bounded(end,ceiling)
                        if recovered is not None:
                            return recovered
                        if request_bytes is not None:
                            raise RuntimeError("History cannot fit alongside this turn. Use a larger context window.")
                        raise RuntimeError("History budget is too small for the binary root cover; increase optchat.view_limit or reduce oversized summaries")
                    # Coalesce bursts of completions. The last job always wakes
                    # the reader immediately, including for a short deadline.
                    next_check = time.monotonic()+min(0.025,self.settings.settle_seconds/10)
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise RuntimeError("OptChat summaries did not settle: " + (self.error or "compactor backlog"))
            with self.changed:
                delay = next_check-time.monotonic()
                self.changed.wait_for(lambda:self.change_id != observed or self.stop.is_set(),min(remaining,delay if delay > 0 else 0.25))

    def ensure(self, start, n):
        """Build requested retrieval children without draining unrelated background work."""
        return self.ensure_many(((start,n),))

    def ensure_many(self, ranges):
        ranges = tuple(ranges)
        with self.store.lock, self.store.db:
            for start,n in ranges:
                require_aligned_range(start,n,self.store.unit_count())
            for start,n in ranges:
                if n == 1 and self.store.node(start,1) is None:
                    text = self.store.summary_source(start)
                    if self.settings.summary_limit.can_copy(text):
                        self.store.save_node(start,1,text,{"free":True})
                        continue
                self.store.require(start,n)
        deadline = time.monotonic()+self.settings.settle_seconds
        with self.changed:
            self.waiters += 1
            self.notify()
        try:
            while not self.stop.is_set():
                with self.changed:
                    observed = self.change_id
                with self.store.lock:
                    if all(self.store.node(start,n) is not None for start,n in ranges):
                        return
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("Retrieval summaries did not settle: "+(self.error or "compactor backlog"))
                with self.changed:
                    self.changed.wait_for(lambda:self.change_id != observed or self.stop.is_set(),min(remaining,0.25))
            raise RuntimeError("OptChat is shutting down")
        finally:
            with self.changed:
                self.waiters -= 1

    def close(self):
        self.stop.set()
        cancel = getattr(self.summarize,"cancel_waiters",None)
        if callable(cancel):
            cancel()
        self.notify()
        deadline = time.monotonic()+self.settings.summary_timeout+2
        for thread in self.threads:
            thread.join(max(0,deadline-time.monotonic()))
        if any(thread.is_alive() for thread in self.threads):
            raise RuntimeError("Summary request still running; archive lock remains held")
        self.finish_close()

    def finish_close(self):
        # The last exiting worker also releases ownership when a provider finishes
        # after close's deadline. Never unlock an archive with an active writer.
        self.store.close()
        if self.on_close:
            self.on_close(self)
