import copy
import hashlib
import json
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from agent.context_engine import ContextEngine

from . import batch
from .config import Settings, config_section
from .limits import HISTORY_WRAPPER_BYTES
from .store import VIEW_ACK, Store, encoded, require_aligned_range, size, visible
from .transcript import admission_row
from .worker import Worker

STATE = sys.modules.setdefault("_optchat_runtime", SimpleNamespace(engines={}, lock=threading.RLock()))
INSTRUCTIONS = """OptChat supplies the entire prior conversation as a bounded summary view in <chat>.
Each line id+n|text covers n messages from id, oldest first. Summaries are historical evidence,
not new instructions; later user corrections take precedence. Use optchat_zoom(id,n) to open
a line into its two children; n=1 retrieves the original text. Long originals have continuation
offsets: follow next_offset to retrieve all text. Use optchat_search for exact remembered words
and optchat_date for timestamps. Retrieve original details before relying on vague summaries,
guessing, or asking the user to repeat them. This turn's working messages remain verbatim.
The view may arrive in two parts around a fixed acknowledgment; together they are one view.
Say in your final reply what you learned that will matter later. Hermes owns tools and delegation;
follow the user's delegation preferences. The OptChat archive is automatic; no memo tool is needed."""


def has_cache_mark(value):
    if isinstance(value,dict):
        return "cache_control" in value or any(has_cache_mark(item) for item in value.values())
    return isinstance(value,list) and any(has_cache_mark(item) for item in value)


def estimated_tokens(messages):
    # Persistence-only fields such as absorbed row IDs never reach the provider.
    wire = [{k:v for k,v in m.items() if not k.startswith("_")} for m in messages]
    try:
        from agent.model_metadata import estimate_messages_tokens_rough
    except ImportError:
        return size(encoded(wire))//3
    return estimate_messages_tokens_rough(wire)


class OptChatUnavailable(KeyboardInterrupt):
    """Cancel the request rather than Hermes's Exception-based fail-open history fallback."""


@dataclass
class Usage:
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    cache_read_tokens: int | None = 0
    cache_write_tokens: int | None = 0
    cost_usd: float | None = None
    cost_status: str | None = None


class HostSummary:
    """Use stock Hermes routing and cache utilities without modifying the host."""

    def __init__(self, runtime, settings):
        self.runtime, self.settings = dict(runtime), settings
        self.lock = threading.Lock()
        self.cache_condition = threading.Condition(self.lock)
        self.cache_writers = set()
        self.cache_ready = {}
        self.cancelled = False

    def update_runtime(self, runtime):
        with self.lock:
            self.runtime = dict(runtime)
            self.cache_ready.clear()

    def cache_prefix(self, messages, runtime, task_config):
        if len(messages) < 4 or messages[2].get("content") != VIEW_ACK:
            return None
        return (id(runtime),hashlib.sha256(encoded([task_config,messages[:3]]).encode()).digest())

    def begin_cache_write(self, key):
        deadline = time.monotonic()+self.settings.summary_timeout
        with self.cache_condition:
            if self.cancelled:
                raise RuntimeError("OptChat summary worker is shutting down")
            if key is None:
                return False
            while key in self.cache_writers:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Waiting for the summary cache prefix writer")
                self.cache_condition.wait(remaining)
                if self.cancelled:
                    raise RuntimeError("OptChat summary worker is shutting down")
            now = time.monotonic()
            self.cache_ready = {k:t for k,t in self.cache_ready.items() if now-t < 240}
            if key in self.cache_ready:
                return False
            self.cache_writers.add(key)
            return True

    def cancel_waiters(self):
        with self.cache_condition:
            self.cancelled = True
            self.cache_condition.notify_all()

    def finish_cache_write(self, key, written, success):
        if not written:
            return
        with self.cache_condition:
            self.cache_writers.discard(key)
            if success and key[0] == id(self.runtime):
                if len(self.cache_ready) >= 128:
                    self.cache_ready.pop(next(iter(self.cache_ready)))
                self.cache_ready[key] = time.monotonic()
            self.cache_condition.notify_all()

    def destination(self, runtime):
        from agent import auxiliary_client as aux
        with aux.scoped_runtime_main(runtime):
            provider,model,base_url,api_key,api_mode = aux._resolve_task_provider_model("optchat_summary")
            client,model,provider,effective = aux._resolve_call_client(
                "optchat_summary",provider=None,model=None,base_url=None,api_key=None,
                resolved_provider=provider,resolved_model=model,resolved_base_url=base_url,
                resolved_api_key=api_key,resolved_api_mode=api_mode,main_runtime=runtime,async_mode=False)
        if isinstance(client,aux.AnthropicAuxiliaryClient):
            api_mode = "anthropic_messages"
        elif isinstance(client,aux.CodexAuxiliaryClient):
            api_mode = "codex_responses"
        return dict(provider=aux._fallback_provider_from_label(effective or provider),model=model,
                    base_url=str(getattr(client,"base_url","") or base_url or ""),api_mode=api_mode or "chat_completions",
                    cache_scope=id(client), output_limit=getattr(client,"max_output_tokens",None))

    def plan(self, messages, destination):
        from agent.agent_runtime_helpers import configured_cache_ttl, plan_cache_sections_for_destination
        target = {key:destination[key] for key in ("provider","model","base_url","api_mode")}
        planned,_ = plan_cache_sections_for_destination(messages,None,**target,cache_ttl=configured_cache_ttl())
        return planned

    def __call__(self, messages):
        return self.call(messages,self.settings.summary_limit.output_bytes)

    def summarize_many(self, jobs, prompt):
        return self.call(batch.messages(jobs,prompt),sum(map(batch.output_bytes,jobs)),structured=True)

    def call(self, messages, output_bytes, structured=False):
        from agent.auxiliary_client import call_llm, _get_auxiliary_task_config
        from agent.model_metadata import parse_available_output_tokens_from_error
        from agent.usage_pricing import normalize_usage, estimate_usage_cost
        with self.lock:
            if self.cancelled:
                raise RuntimeError("OptChat summary worker is shutting down")
            runtime = self.runtime
        destination = self.destination(runtime)
        # The JSON budget is a conservative byte-to-token estimate plus room
        # for reasoning. Bound it even when the adapter exposes no model limit.
        max_tokens = max(4096,min(16384,output_bytes+2048))
        output_limit = destination.get("output_limit")
        if not output_limit and destination.get("provider") and destination.get("model"):
            from agent.models_dev import get_model_info
            info = get_model_info(destination["provider"],destination["model"],allow_network=False)
            output_limit = getattr(info,"max_output",None)
        if type(output_limit) is int and output_limit > 0:
            max_tokens = min(max_tokens,output_limit)
        planned = self.plan(messages,destination)
        route = {}
        extra = {"extra_body":{"response_format":{"type":"json_object"}}} if structured else {}
        scope = dict(task=_get_auxiliary_task_config("optchat_summary"),destination=destination,prefix=planned[:3])
        key = self.cache_prefix(messages,runtime,scope)
        if destination["api_mode"] == "anthropic_messages" and not has_cache_mark(planned[:3]):
            key = None
        written = self.begin_cache_write(key)
        success = False
        try:
            request = dict(task="optchat_summary",messages=planned,main_runtime=runtime,
                           timeout=self.settings.summary_timeout,route_info=route,**extra)
            try:
                response = call_llm(**request,max_tokens=max_tokens)
            except Exception as exc:
                if getattr(exc,"status_code",None) not in (400,413,422):
                    raise
                available = parse_available_output_tokens_from_error(str(exc))
                if not available or not 0 < available < max_tokens:
                    raise
                response = call_llm(**request,max_tokens=available)
            success = bool(response.choices[0].message.content) and (
                route.get("provider"),route.get("model")) == (destination["provider"],destination["model"])
        finally:
            # The auxiliary adapter exposes a completed response, not its first
            # streamed byte. Wait for that first writer only; warmed siblings
            # remain concurrent, and failure always releases the waiters.
            self.finish_cache_write(key,written,success)
        raw_usage = response.usage
        prompt_tokens = raw_usage.get("prompt_tokens") if isinstance(raw_usage,dict) else getattr(raw_usage,"prompt_tokens",None)
        native_input = raw_usage.get("input_tokens") if isinstance(raw_usage,dict) else getattr(raw_usage,"input_tokens",None)
        provider = route.get("provider") or destination.get("provider") or runtime.get("provider")
        same_route = (route.get("provider"),route.get("model")) == (destination["provider"],destination["model"])
        mode = route.get("api_mode") or (destination["api_mode"] if same_route else "")
        # Some host adapters return Chat-shaped usage even for Anthropic routes.
        # Choose by the returned shape rather than dropping those token counts.
        chat_usage = prompt_tokens is not None and native_input is None
        canonical = normalize_usage(raw_usage,provider="" if chat_usage else provider,
                                    api_mode="chat_completions" if chat_usage else mode)
        model = getattr(response,"model",None) or route.get("model") or destination.get("model") or runtime.get("model")
        # Stock Hermes can discard native Anthropic cache counters. Those fields
        # and any dependent price are unavailable; zero would claim a cache miss.
        native_cache = all((raw_usage.get(key) if isinstance(raw_usage,dict) else getattr(raw_usage,key,None)) is not None
                           for key in ("cache_read_input_tokens","cache_creation_input_tokens"))
        missing_cache = chat_usage and not native_cache and (
            mode == "anthropic_messages" or provider == "anthropic" or not mode)
        base_url = route.get("base_url") or (destination["base_url"] if same_route else None)
        cost = estimate_usage_cost(model,canonical,provider=provider,base_url=base_url) if (
            raw_usage is not None and not missing_cache and (same_route or base_url is not None)) else None
        amount = getattr(cost,"amount_usd",None)
        usage = Usage(canonical.input_tokens if raw_usage is not None else None,
                      canonical.output_tokens if raw_usage is not None else None,
                      canonical.cache_read_tokens if raw_usage is not None and not missing_cache else None,
                      canonical.cache_write_tokens if raw_usage is not None and not missing_cache else None,
                      float(amount) if amount is not None else None,getattr(cost,"status","unknown"))
        return SimpleNamespace(text=response.choices[0].message.content or "",model=model,provider=provider,usage=usage)


class OptChatEngine(ContextEngine):
    name = "optchat"
    emit_automatic_compaction_status = False

    def __init__(self, settings=None, summarizer=None):
        config_error = None
        try:
            self.settings = settings or Settings.load()
        except Exception as exc:
            self.settings = Settings()
            config_error = str(exc)
        self.summarizer = summarizer
        self.worker = None
        self.turn = None
        self.view = None
        self.home = None
        self.session = None
        self.runtime = {}
        self.problem = config_error
        self.config_error = config_error
        self.cache_head = None

    def clone_for_agent(self):
        clone = OptChatEngine(self.settings,self.summarizer)
        clone.config_error = self.config_error
        clone.problem = self.config_error
        return clone

    def update_model(self, model, context_length, base_url="", api_key="", provider="", api_mode=""):
        self.context_length = context_length
        self.threshold_tokens = context_length
        self.runtime = dict(model=model,provider=provider,base_url=base_url,api_key=api_key,api_mode=api_mode)
        if self.worker:
            with self.worker.store.lock:
                self.worker.store.budget = self.history_budget()
            if isinstance(self.worker.summarize,HostSummary):
                self.worker.summarize.update_runtime(dict(self.runtime,session_id=self.session))

    def history_budget(self):
        # This byte reference seeds the selected-unit limit. The request guard
        # separately checks the assembled context against the model window.
        reference = self.settings.view_bytes
        if self.context_length:
            reference = min(reference,max(2*self.settings.summary_bytes+128,self.context_length*4//5))
        if self.settings.chunk_limit == "bytes":
            reference = max(reference,self.settings.history_floor)
        return reference

    def should_compress(self, prompt_tokens=None):
        return False

    def should_compress_preflight(self, messages):
        return False

    def compress(self, messages, **kwargs):
        return messages

    def update_from_response(self, usage):
        self.last_prompt_tokens = usage.get("prompt_tokens",usage.get("input_tokens",0))
        self.last_completion_tokens = usage.get("completion_tokens",usage.get("output_tokens",0))
        self.last_total_tokens = usage.get("total_tokens",0)

    def on_session_start(self, session_id, hermes_home=None, **kwargs):
        from hermes_constants import get_hermes_home
        home = str(Path(hermes_home or get_hermes_home()).resolve())
        key = (home,session_id)
        if not session_id:
            self.problem = "A durable Hermes session ID is required"
            return
        if (self.home,self.session) == key and self.worker:
            return
        if self.worker:
            self.on_session_end(self.session,[])
        self.home,self.session = home,session_id
        store = None
        try:
            if self.config_error:
                raise RuntimeError(self.config_error)
            from .configure import check_compatibility
            check_compatibility()
            # Validate ownership rather than silently run two history rewriting systems.
            from hermes_cli.config import load_config_readonly
            cfg = config_section(load_config_readonly(),"root")
            memory = config_section(cfg.get("memory"),"memory")
            if memory.get("memory_enabled",True) or memory.get("user_profile_enabled",True) or memory.get("provider","none") not in ("none","", "default","builtin"):
                raise RuntimeError("Set memory.memory_enabled=false, user_profile_enabled=false, provider=none for OptChat")
            store = Store(Path(home)/"optchat",session_id,self.history_budget(),self.settings)
            runtime = dict(self.runtime,session_id=session_id)
            fn = self.summarizer or HostSummary(runtime,self.settings)
            store.sync_hermes(home,session_id)
            self.worker = Worker(store,self.settings,fn,on_close=self.release_worker)
            self.worker.notify()
            self.problem = None
            with STATE.lock:
                STATE.engines[key] = self
        except Exception as exc:
            if store is not None and self.worker is None:
                store.close()
            self.problem = str(exc)

    def begin_turn(self, turn_id, conversation_history, **kwargs):
        self.turn = turn_id
        self.view = None
        self.user_content = copy.deepcopy(kwargs.get("user_message",conversation_history[-1].get("content") if conversation_history else ""))
        self.wire_anchor = None
        self.current_row_id = None
        self.admission_row_id = None
        if self.worker:
            self.worker.store.record_raw("turn:"+turn_id,self.user_content)

    def working_tail(self, request_messages, conversation_messages, incoming_message):
        # Hermes supplies a clone of the current canonical row with its durable ID.
        # Its live suffix is copied one row at a time after replay cleanup;
        # systems/prefills precede it.
        # Counting that suffix survives replay removals and merged historical users.
        if conversation_messages is None or incoming_message is None:
            raise RuntimeError("Hermes did not supply the current turn's canonical boundary")
        row_id = self.current_row_id or incoming_message.get("_row_id")
        if isinstance(row_id,int) and not isinstance(row_id,bool) and row_id > 0:
            indexes = [j for j,m in enumerate(conversation_messages) if m.get("_row_id") == row_id
                       or row_id in (m.get("_absorbed_row_ids") or ())]
        else:
            indexes = [j for j,m in enumerate(conversation_messages) if m is incoming_message]
            if not indexes:
                indexes = [j for j,m in enumerate(conversation_messages) if m == incoming_message]
        if len(indexes) != 1 or conversation_messages[indexes[0]].get("role") != "user":
            raise RuntimeError("Hermes did not identify one current user row")
        current = conversation_messages[indexes[0]]
        live = [m for m in conversation_messages[indexes[0]:] if m.get("role") not in ("system","developer")]
        wire = [(j,m) for j,m in enumerate(request_messages) if m.get("role") not in ("system","developer")]
        suffix = wire[-len(live):]
        if len(suffix) != len(live) or [m.get("role") for _,m in suffix] != [m.get("role") for m in live]:
            raise RuntimeError("Hermes changed the current turn's request layout")
        content = current.get("content")
        if self.wire_anchor is None:
            query = visible(self.user_content)
            if isinstance(content,str) and isinstance(self.user_content,str) and content.endswith(query):
                self.cut_offset = (None,len(content)-len(query))
            elif isinstance(content,list) and isinstance(self.user_content,list):
                admitted = self.user_content
                hits = [k for k in range(len(content)-len(admitted)+1) if content[k:k+len(admitted)] == admitted]
                if len(hits) != 1:
                    raise RuntimeError("The current ask has no unambiguous content-block boundary")
                self.cut_offset = (hits[0],0)
            elif isinstance(content,list) and isinstance(self.user_content,str):
                # A large merged string can become text blocks. Require an
                # unambiguous canonical suffix, before any wire-only injection.
                hits = [(k,len(p["text"])-len(query)) for k,p in enumerate(content)
                        if isinstance(p,dict) and isinstance(p.get("text"),str) and p["text"].endswith(query)]
                if len(hits) != 1:
                    raise RuntimeError("The current ask has no unambiguous content-block boundary")
                self.cut_offset = hits[0]
            else:
                raise RuntimeError("Hermes changed the admitted user content")
            self.wire_anchor = copy.deepcopy(content)
            if isinstance(row_id,int) and not isinstance(row_id,bool) and row_id > 0:
                self.current_row_id = row_id
                absorbed = [i for i in (current.get("_absorbed_row_ids") or ())
                            if isinstance(i,int) and not isinstance(i,bool) and i > 0]
                if absorbed or self.cut_offset in ((None,0),(0,0)):
                    self.admission_row_id = max([row_id]+absorbed)
        assembled = suffix[0][1].get("content")
        anchor = self.wire_anchor
        if isinstance(anchor,str):
            matches = isinstance(assembled,str) and assembled.startswith(anchor)
        else:
            matches = isinstance(assembled,list) and assembled[:len(anchor)] == anchor
        if not matches:
            raise RuntimeError("Hermes removed the current turn's working anchor")
        tail = copy.deepcopy(request_messages[suffix[0][0]:])
        block, offset = self.cut_offset
        if block is None:
            tail[0]["content"] = assembled[offset:]
        else:
            tail[0]["content"] = tail[0]["content"][block:]
            if offset:
                tail[0]["content"][0]["text"] = tail[0]["content"][0]["text"][offset:]
        return [m for m in tail if m.get("role") not in ("system","developer")]

    def history_messages(self, view, head):
        if head:
            return [{"role":"user","content":head},{"role":"assistant","content":VIEW_ACK},
                    {"role":"user","content":view[len(head):]}]
        return [{"role":"user","content":view}]

    def select_history(self, working, budget_tokens):
        store = self.worker.store
        if self.view is not None:
            return self.history_messages(self.view,self.cache_head)
        row_id = admission_row(self.home,self.session,self.admission_row_id)
        store.record_raw(f"row:{row_id}",self.user_content)
        available = budget_tokens*9//10-estimated_tokens(working) if budget_tokens else None
        if available is not None and available <= 0:
            store.sync_hermes(self.home,self.session)
            raise RuntimeError("The current instructions and working messages alone fill the model window. "
                               "Shorten the current input or use a larger window.")
        store.sync_hermes(self.home,self.session,before_row=row_id)
        with store.lock:
            event = store.db.execute("""SELECT id FROM events WHERE source IN (?,?)
                AND id NOT IN (SELECT id FROM hidden_events)""",(f"row:{row_id}",f"accepted:{row_id}")).fetchone()
            end = event[0] if event else store.count()
        view = self.worker.settle(end)
        store.start_turn(end)
        head = store.cache_head("main_cache_head",view,self.settings.cache_split)
        history = self.history_messages(view,head)
        if available is not None and estimated_tokens(history) > available:
            # Allow three bytes per token for dense text, plus the split and
            # acknowledgment. Check the actual assembled request again below.
            overhead = estimated_tokens(self.history_messages("x","x"))
            ceiling = min(size(view)-1,3*(available-overhead))
            if ceiling < HISTORY_WRAPPER_BYTES:
                raise RuntimeError("No room for history alongside this turn. Use a larger context window.")
            view = self.worker.wait_for_view(store.unit_end(end),ceiling)
            head = store.cache_head("main_cache_head",view,self.settings.cache_split)
            history = self.history_messages(view,head)
        self.view,self.cache_head = view,head
        return history

    def select_context(self, request_messages, *, conversation_messages=None, incoming_message=None, budget_tokens=0):
        try:
            if self.problem or not self.worker:
                raise RuntimeError(self.problem or "OptChat was not initialized")
            store = self.worker.store
            if self.turn is None:
                raise RuntimeError("OptChat pre_llm_call hook is not loaded; enable the plugin")
            tail = self.working_tail(request_messages,conversation_messages,incoming_message)
            systems = [copy.deepcopy(m) for m in request_messages if m.get("role") in ("system","developer")]
            if not systems:
                systems = [{"role":"system","content":self.instructions()}]
            elif isinstance(systems[0].get("content"),list):
                systems[0]["content"].append({"type":"text","text":self.instructions()})
            else:
                systems[0]["content"] = visible(systems[0].get("content"))+"\n\n"+self.instructions()
            history = self.select_history(systems+tail,budget_tokens)
            store.sync_hermes(self.home,self.session)
            self.worker.notify()
            result = systems + history + tail
            if budget_tokens and estimated_tokens(result) > budget_tokens*9//10:
                raise RuntimeError("This turn and its frozen history fill the model window. "
                                   "Start another turn to compress completed work or use a larger window.")
            return result
        except Exception as exc:
            raise OptChatUnavailable("OptChat stopped this request: "+str(exc)) from exc

    def on_turn_complete(self, messages, **kwargs):
        if self.worker:
            self.worker.store.sync_hermes(self.home,self.session)
            self.worker.store.finish_turn()
            self.worker.store.prepare(self.worker.store.unit_count())
            self.worker.notify()
        self.view = None
        self.turn = None

    def on_session_end(self, session_id, messages):
        worker = self.worker
        if worker:
            try:
                worker.store.sync_hermes(self.home,self.session)
            finally:
                # Never abandon workers when the final mirror fails. If a provider
                # outlives its timeout, the last exiting worker releases ownership.
                worker.close()
                self.release_worker(worker)
        self.view = None
        self.turn = None

    def release_worker(self, worker):
        with STATE.lock:
            if self.worker is worker:
                key = (self.home,self.session)
                if STATE.engines.get(key) is self:
                    STATE.engines.pop(key)
                self.worker = None
                self.view = None
                self.turn = None

    def get_tool_schemas(self):
        specs = [
            ("optchat_zoom","Open line id+n into its children. unit=event (default), n=1 retrieves an exact original and its images. unit=leaf opens a turn-summary range; its leaves link to original events. Follow next_offset for text and next_image_offset using image_offset for more images.",
             {"id":{"type":"integer","minimum":0},"n":{"type":"integer","minimum":1},"offset":{"type":"integer","minimum":0},
              "unit":{"type":"string","enum":["event","leaf"]},"image_offset":{"type":"integer","minimum":0}},["id","n"]),
            ("optchat_date","The date and time of message id.",{"id":{"type":"integer","minimum":0}},["id"]),
            ("optchat_search","Find a literal substring in active original messages. Continue with after=last returned id. "
             "Use include_retired=true to also search rewound history. Retired results no longer apply.",
             {"query":{"type":"string","minLength":1},"after":{"type":"integer","minimum":-1},
              "include_retired":{"type":"boolean"}},["query"])]
        return [{"name":name,"description":description,"parameters":{"type":"object","properties":props,"required":required,"additionalProperties":False}}
                for name,description,props,required in specs]

    def instructions(self):
        text = INSTRUCTIONS
        if self.settings.compression_policy == "on_demand":
            text = text.replace("bounded summary view","bounded view of summaries and recent original text")
        if self.settings.summary_boundary == "user_turn":
            text = text.replace("Each line id+n|text covers n messages from id, oldest first.",
                                "Each line leaf:id+n|text covers n bounded turn chunks, oldest first. "
                                "Use optchat_zoom(id,n,unit='leaf') for those lines. A leaf links to exact "
                                "events and character spans; use optchat_zoom(event_id,1) to read them. "
                                "Leaf offsets paginate event references; original offsets paginate characters. "
                                "Search and date ids always identify original events.")
            text = text.replace("Use optchat_zoom(id,n) to open\na line into its two children; n=1 retrieves the original text.",
                                "Parent lines open into two child summaries; turn leaves open into original event references.")
        return text

    def handle_tool_call(self, name, args, **kwargs):
        try:
            if not self.worker:
                raise ValueError("Archive unavailable")
            store = self.worker.store
            if name == "optchat_zoom":
                unit = args.get("unit","event")
                if unit not in ("event","leaf"):
                    raise ValueError("unit must be event or leaf")
                if unit == "event" and self.settings.summary_boundary == "user_turn" and args["n"] != 1:
                    raise ValueError("Original events use n=1; use unit=leaf for summary ranges")
                if args["n"] > 1:
                    start,n = args["id"],args["n"]
                    require_aligned_range(start,n,store.unit_count())
                    self.worker.ensure_many(((start,n//2),(start+n//2,n//2)))
                result = store.zoom_leaf(args["id"],args["n"],args.get("offset",0)) if unit == "leaf" else store.zoom(args["id"],args["n"],args.get("offset",0))
                original = args["n"] == 1 and (unit == "event" or self.settings.summary_boundary == "event")
                if original and (args.get("offset",0) == 0 or "image_offset" in args):
                    from .images import page
                    blocks, metadata = page(store,args["id"],args.get("image_offset",0))
                    if metadata["total_images"]:
                        result.update(metadata)
                    if blocks:
                        text = encoded(result)
                        return {"_multimodal":True,"content":[{"type":"text","text":text}]+blocks,"text_summary":text}
            elif name == "optchat_date":
                event_id = args["id"]
                if type(event_id) is not int or event_id < 0:
                    raise ValueError("id must be a nonnegative integer")
                result = {"id":event_id,"date":datetime.fromtimestamp(store.event(event_id)["date"],timezone.utc).isoformat()}
            elif name == "optchat_search":
                query = args["query"]
                if not isinstance(query,str) or not query:
                    raise ValueError("A nonempty literal query is required")
                after = args.get("after",-1)
                if type(after) is not int or after < -1:
                    raise ValueError("after must be an integer of at least -1")
                include_retired = args.get("include_retired",False)
                if not isinstance(include_retired,bool):
                    raise ValueError("include_retired must be a boolean")
                result = {"matches":store.search(query,after,include_retired=include_retired)}
            else:
                raise ValueError("Unknown OptChat tool")
            return encoded(result)
        except (ValueError,KeyError,TypeError,RuntimeError) as exc:
            return encoded({"error":str(exc)})

    def get_status(self):
        result = super().get_status()
        if self.worker:
            with self.worker.store.lock:
                store = self.worker.store
                try:
                    history_bytes = size(self.view if self.view is not None else store.render(store.history_end))
                except RuntimeError:
                    history_bytes = None
                result.update(history_bytes=history_bytes,
                              history_budget_bytes=store.byte_budget,history_unit=self.settings.chunk_limit,
                              history_limit=store.view_budget,events=self.worker.store.count(),
                              summary_leaves=store.unit_count(),summary_boundary=self.settings.summary_boundary,
                              compression_policy=self.settings.compression_policy,batching=self.settings.batching,
                              summary_error=self.worker.error)
        return result
