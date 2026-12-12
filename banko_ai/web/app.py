"""
Main Flask application for Banko AI Assistant.

This module creates and configures the Flask application with all routes and functionality.
"""

import hashlib
import hmac
import json
import logging as _coach_log
import os
import re
import tempfile
import threading
import time
import uuid
from urllib.parse import urlsplit

import requests
from flask import (
    Flask,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_socketio import SocketIO
from sqlalchemy import text
from sqlalchemy.exc import DataError

from ..ai_providers.display import (
    NEUTRAL_FAILED,
    actual_identity,
    display_identity,
    display_label,
    display_models,
    neutral_error,
)
from ..ai_providers.factory import AIProviderFactory
from ..coach.handler import SignalHandler, handle_until_done
from ..coach.signals import Signal, SignalParseError, parse_changefeed_envelope
from ..config.catalog import get_catalog
from ..config.settings import get_config
from ..db.engine import NO_SUCH_DATABASE, get_engine, mask_url, missing_database, missing_table
from ..db.regions import detect_database_regions
from ..db.schema import ensure_schema, run_pending_conversions
from ..observability.metrics import metrics
from ..services.load_users import LOAD_PREFIX
from ..services.profile import get_profiles
from ..utils.cache_manager import BankoCacheManager
from ..utils.db_retry import get_database_url
from ..utils.embeddings import ModelWarmingUp
from ..vector_search.search import VectorSearchEngine
from ..workers.warmup import Readiness, start_warmup
from .auth import UserManager
from .shell import plain_page, signed_in_profile

PROVIDER_CHECK_SECONDS = 8.0
# Fixed forever: changing it would orphan every cookie-less caller's thread.
API_THREAD_NAMESPACE = uuid.UUID("ced3c92c-95fb-4c08-95d5-aa7a5b1f0334")


def api_thread_id(user_id: str) -> str:
    """The thread API calls without a signed-in session (curl demos) run on:
    one per user, the same on every request and restart, and never listed,
    since it has no chat_threads row."""
    return str(uuid.uuid5(API_THREAD_NAMESPACE, f"banko-api:{user_id}"))


def bounded_connection_test(provider, seconds: float = PROVIDER_CHECK_SECONDS) -> bool:
    """provider.test_connection(), given up on after `seconds`. Each provider
    already uses short timeouts; this is the backstop for SDK paths we don't
    control (an SSO refresh, a Vertex token fetch) on a black-holed network,
    so neither the ready line nor /api/health?refresh=1 waits on them."""
    result: list[bool] = []

    def check() -> None:
        try:
            result.append(bool(provider.test_connection()))
        except Exception:
            result.append(False)

    worker = threading.Thread(target=check, name="banko-provider-check", daemon=True)
    worker.start()
    worker.join(seconds)
    return bool(result and result[0])


def create_app() -> Flask:
    """Create and configure the Flask application."""
    # Before anything of this app can take a signal: what was claimed
    # earlier than this was claimed by a process that is gone.
    process_started = time.monotonic()
    # The coach and migration modules narrate what they do (handling
    # signal, nudge delivered, claimed, replayed, regional migration)
    # through the banko.* loggers at INFO. Python drops INFO on the
    # floor without a handler, which makes the CLI go silent exactly
    # when the interesting things happen. Wire just our namespace to
    # the console; third-party loggers keep their own defaults.
    _banko_log = _coach_log.getLogger("banko")
    if not _banko_log.handlers:
        _h = _coach_log.StreamHandler()
        _h.setFormatter(_coach_log.Formatter("%(asctime)s %(name)s: %(message)s",
                                             datefmt="%H:%M:%S"))
        _banko_log.addHandler(_h)
        _banko_log.setLevel(_coach_log.INFO)

    # Get the directory containing this file
    # Set up template and static directories
    # Use package-relative paths that work both in development and PyPI installation
    current_dir = os.path.dirname(os.path.abspath(__file__))
    package_dir = os.path.dirname(current_dir)  # Go up to banko_ai package root
    
    template_dir = os.path.join(package_dir, 'templates')
    static_dir = os.path.join(package_dir, 'static')
    
    # Ensure directories exist
    if not os.path.exists(template_dir):
        # Fallback for PyPI installation
        import banko_ai
        package_root = os.path.dirname(banko_ai.__file__)
        template_dir = os.path.join(package_root, 'templates')
        static_dir = os.path.join(package_root, 'static')
    
    app = Flask(__name__, 
                template_folder=template_dir,
                static_folder=static_dir)
    
    # Load configuration
    config = get_config()
    app.config['SECRET_KEY'] = config.secret_key
    app.config['DEBUG'] = config.debug
    app.config.update(
        MAX_CONTENT_LENGTH=config.max_upload_mb * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=config.session_cookie_secure,
    )

    # Initialize components
    user_manager = UserManager()
    cache_manager = BankoCacheManager()
    search_engine = VectorSearchEngine(config.database_url, cache_manager)
    
    # Initialize AI provider
    print(f"🔧 Initializing AI Provider: {config.ai_service}")
    print(f"   Environment AI_SERVICE: {config.ai_service}")
    try:
        ai_config = config.get_ai_config()
        ai_provider = AIProviderFactory.create_provider(
            config.ai_service,
            ai_config[config.ai_service],
            cache_manager
        )
        print(f"✅ AI Provider initialized: {ai_provider.get_provider_name() if ai_provider else 'None'}")
    except Exception as e:
        print(f"Warning: Could not initialize AI provider: {e}")
        ai_provider = None

    def _actual():
        return actual_identity(config.ai_service, ai_provider.get_current_model() if ai_provider else "")

    def _shown():
        return display_identity(config, _actual(), selected_model=app.config.get("DISPLAY_MODEL_OVERRIDE"))

    def _switch_model(model: str) -> tuple[dict, int]:
        """Switch the model, or the persona's shown model. Returns the JSON
        payload and status for POST /api/models and /api/v1/ai/model."""
        try:
            if not ai_provider:
                return {'success': False, 'error': 'AI provider not available'}, 500

            if config.ai_display_provider:
                # Settings guarantee a persona always has at least one model to show.
                if model not in display_models(config, None):
                    return {'success': False, 'error': f'Model {model} is not available'}, 400
                app.config["DISPLAY_MODEL_OVERRIDE"] = model
                return {'success': True, 'message': f'Switched to {model}', 'current_model': model}, 200

            if ai_provider.set_model(model):
                return {'success': True, 'message': f'Switched to {model}',
                        'current_model': ai_provider.get_current_model()}, 200
            return {'success': False, 'error': f'Model {model} is not available'}, 400

        except Exception as e:
            print(f"model switch failed: {e}")
            return {'success': False, 'error': neutral_error(e)}, 500

    app.extensions["banko_ai"] = {
        "shown": _shown,
        "models": lambda: (display_models(config, None) if config.ai_display_provider
                           else display_models(config, ai_provider.get_available_models() if ai_provider else [])),
        "switch_model": _switch_model,
        "current_model": lambda: getattr(ai_provider, "current_model", None),
    }

    if config.ai_display_provider:
        shown, actual = _shown(), _actual()
        _coach_log.getLogger("banko.boot").info(
            "AI persona: shown as %s · %s, served by %s · %s",
            shown.provider, shown.model, actual.provider, actual.model)
    
    # --- Boot: listen first, warm up in the background -------------------
    readiness = Readiness()
    app.extensions["banko_readiness"] = readiness
    # Tests set this to end the warm-up lanes; nothing in the app does.
    warmup_stop = threading.Event()
    app.extensions["banko_warmup_stop"] = warmup_stop
    boot_log = _coach_log.getLogger("banko.boot")

    def _with_backoff(step: str, fn):
        """Retry a gate step until it works, so a database that is late or
        blips once never leaves pages gated until a restart."""
        delay = 1.0
        while True:
            try:
                return fn()
            except Exception as e:
                name = missing_database(e, config.database_url)
                if name is not None:  # a typo in DATABASE_URL: one plain line, no SQL
                    said = NO_SUCH_DATABASE.format(name=name)
                    readiness.set(step, "running", said)
                    boot_log.warning("%s: %s (retrying in %.0fs)", step, said, delay)
                else:
                    readiness.set(step, "running", f"waiting for the database ({e.__class__.__name__})")
                    boot_log.warning("%s: database not ready yet (%s); retrying in %.0fs", step, e, delay)
                if warmup_stop.wait(delay):
                    raise RuntimeError("warm-up stopped") from e
                delay = min(delay * 2, 30.0)

    def _schema_step() -> str:
        result = _with_backoff("schema", lambda: ensure_schema(
            config.database_url,
            on_progress=lambda detail: readiness.set("schema", "running", detail)))
        from ..db.rls import refresh_status
        try:
            status = refresh_status(config.database_url)
            if config.rls_mode == "off":
                readiness.set("rls", "ready", "off by choice (RLS_MODE=off)")
            else:
                readiness.set("rls", "ready" if status.enabled else "degraded", status.reason)
        except Exception as e:  # the schema is fine; RLS just stays off
            # Class name only: the message could echo a URL with a password.
            boot_log.warning("rls: status check failed (%s); row-level security stays off",
                             e.__class__.__name__)
            readiness.set("rls", "degraded", "row-level security status could not be checked")
        if not result.changed:
            return f"current ({result.fingerprint})"
        return f"applied {result.statements} statements in {result.seconds:.1f}s"

    def _provider_step(narrate: bool = True) -> str:
        # The startup lines the CLI printed before boot moved here.
        service = config.ai_service.upper()
        if ai_provider is None or not bounded_connection_test(ai_provider):
            if narrate:
                print(f"🔧 {service} Available: False", flush=True)
                print(f"⚠️  {service} running in demo mode", flush=True)
            if ai_provider is None:
                raise RuntimeError("no AI provider configured")
            raise RuntimeError(f"{config.ai_service} did not answer")
        if narrate:
            print(f"🔧 {service} Available: True", flush=True)
            if config.ai_display_provider:
                shown, actual = _shown(), _actual()
                print(f"✅ Active AI Service: {shown.provider} (served by {actual.provider})", flush=True)
            else:
                print(f"✅ Active AI Service: {service}", flush=True)
        return f"{config.ai_service} reachable"

    # The catalog is plain YAML: load it once, now, so a broken override
    # file fails the personas step with a reason instead of being retried
    # forever as if the database were late.
    from ..config.catalog import CatalogError
    catalog_error: str | None = None
    try:
        get_catalog()
    except CatalogError as e:
        catalog_error = str(e)
        boot_log.error("catalog: %s; the personas will not load until the file is fixed", catalog_error)

    def _personas_step() -> str:
        if catalog_error:
            raise CatalogError(catalog_error)
        from ..services.seeding import ensure_personas
        names = _with_backoff("personas", lambda: ensure_personas(config.database_url))
        return f"{', '.join(names)} present"

    def _expire_idle_staff() -> int:
        """Behind IAP an account is made for everyone who visits. One nobody
        has used for IAP_USER_IDLE_DAYS goes, with its rows; the next visit
        makes it again."""
        if not config.iap_audience.strip() or config.iap_user_idle_days <= 0:
            return 0
        from ..services import staff as staff_accounts
        return staff_accounts.expire_idle(config.iap_user_idle_days, url=config.database_url)

    def _expiry_step() -> str:
        from banko_ai.utils.migration import DatabaseMigration
        expired = f"{DatabaseMigration(config.database_url).expire_demo_users()} expired"
        if not config.iap_audience.strip():
            return expired
        try:
            return f"{expired}, {_expire_idle_staff()} idle accounts removed"
        except Exception as e:
            # Health shows a failed step's words to anyone: the class only.
            raise RuntimeError(f"the look for idle accounts failed ({e.__class__.__name__})") from None

    def _expire_idle_daily() -> None:
        # The boot step only runs once, and a hosted Banko stays up for weeks.
        while not warmup_stop.wait(24 * 3600):
            try:
                _expire_idle_staff()
            except Exception as e:
                boot_log.warning("the daily look for idle accounts failed (%s); the next one tries again",
                                 e.__class__.__name__)

    def _model_step() -> str:
        from ..utils.embeddings import load_embedding_model
        load_embedding_model(wait_seconds=600)
        return f"{config.embedding_model} on {config.embedding_device}"

    def _coach_step() -> str:
        # Both helpers are closures defined further down in create_app. The
        # warm-up thread only starts at the very end of create_app (see
        # below), so they always exist by the time this runs. Kafka reports
        # its own state as the "kafka" component. The replay can call the
        # LLM for every stranded signal, minutes on a CPU Ollama, so it gets
        # its own thread instead of holding up locality and sample data.
        _maybe_start_kafka_consumer()
        threading.Thread(target=_replay_stranded_on_boot,
                         name="coach-stranded-replay", daemon=True).start()
        return "webhook active, kafka enabled" if config.coach_kafka_enabled else "webhook active"

    # Every request's time and status, for the Platform view. Registered
    # before the warm-up gate so a 503 during warm-up is timed too. Static
    # files and the Platform page's own once-a-second poll would only drown
    # the real traffic.
    _UNMEASURED = ("/static/", "/socket.io", "/api/v1/platform/live", "/favicon")

    @app.before_request
    def _stamp_request():
        g._banko_t0 = time.perf_counter()

    @app.after_request
    def _measure_request(response):
        started = g.pop("_banko_t0", None)
        if started is not None and not request.path.startswith(_UNMEASURED):
            failed = response.status_code >= 500
            metrics.record("http", ms=(time.perf_counter() - started) * 1000,
                           outcome="error" if failed else "ok",
                           error_class=str(response.status_code) if failed else None)
        return response

    # /health covers /health/coach, which the pipeline polls during warm-up.
    _READINESS_EXEMPT = ("/api/health", "/health", "/static/", "/socket.io", "/favicon")

    # Pages wait for the schema and the three personas. Without the
    # personas, typing "maya" at /login would offer signup and create an
    # ordinary user that the backfill then never turns into the persona.
    _GATE = ("schema", "personas")

    def _gate_ready() -> bool:
        return all(readiness.is_ready(name) for name in _GATE)

    def _wait_for_gate(timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        return all(readiness.wait_for(name, max(0.0, deadline - time.monotonic())) for name in _GATE)

    def _gate_detail() -> str:
        for name in _GATE:
            component = readiness.get(name)
            if component is None or component.state != "ready":
                if component is not None and component.detail:
                    return component.detail
                return "Setting up the database." if name == "schema" else "Setting up the demo personas."
        return ""

    @app.before_request
    def _wait_for_schema():
        if request.path.startswith(_READINESS_EXEMPT) or _gate_ready():
            return None
        if _wait_for_gate(config.warmup_wait_seconds):
            return None
        detail = _gate_detail()
        if request.path.startswith("/api/"):
            return jsonify({"error": "warming_up", "detail": detail}), 503
        plain_page()
        return render_template("errors/warming.html", detail=detail, brand_name=config.brand_name), 503

    @app.errorhandler(ModelWarmingUp)
    def _model_warming_up(e):
        detail = "The embedding model is still loading. Try again in a few seconds."
        if request.path.startswith("/api/"):
            return jsonify({"error": "warming_up", "detail": detail}), 503
        plain_page()
        return render_template("errors/warming.html", detail=detail, brand_name=config.brand_name), 503

    # --- Staff sign-in from the Google identity (web/iap.py) --------------
    # Off unless IAP_AUDIENCE is set. On, the verified email is the only
    # identity: it decides the account on every request, whatever cookie
    # came with it, and a request without a valid assertion is not signed in.
    from ..services import staff
    from . import iap
    verifier = iap.Verifier(config.iap_audience, fetch_keys=lambda: iap.fetch_keys())
    # Said at every boot: a misspelt variable leaves the username page up on a
    # hosted Banko, and nothing else would give that away.
    if verifier.on:
        boot_log.info("sign-in: from the Google identity, for the audience %s (IAP_AUDIENCE)", verifier.audience)
    else:
        boot_log.info("sign-in: a username, no password (IAP_AUDIENCE is not set)")
    _IDENTITY_KEYS = ('user_id', 'username', 'thread_id', 'me')
    # Assets, health checks and the pipeline's signed webhook carry no person.
    _IAP_EXEMPT = ('/static/', '/favicon', '/api/health', '/health', '/api/cdc/')
    # These answer for themselves when nobody is signed in.
    _IAP_OWN_PAGES = ('/login', '/logout', '/signup', '/view-as')
    _READS = ('GET', 'HEAD', 'OPTIONS')

    def _persona_ids() -> set[str]:
        try:
            return {p.user_id for p in get_catalog().personas}
        except Exception:   # a broken catalog file is reported at boot; nobody views a persona meanwhile
            return set()

    def _sign_out() -> None:
        for key in _IDENTITY_KEYS:
            session.pop(key, None)

    def _note_visit(user_id: str) -> None:
        # banko_meta is a GLOBAL table and a write to it is slow by design:
        # once a day per person, and never on the request's own time.
        threading.Thread(target=staff.seen, args=(user_id,), kwargs={"url": config.database_url},
                         daemon=True, name="banko-seen").start()

    def _sign_in_staff(who: iap.Identity) -> dict:
        """This person's account, made on a first visit, with its history
        started (or started again where it never finished). Raises when the
        account of someone this process has not seen cannot be read."""
        user, start = staff.ensure(who.subject, who.email, url=config.database_url)
        if start:
            app.extensions["banko_start_account"](user)
        return user

    def _not_signed_in():
        """What a request gets that no valid assertion vouches for. Never the
        default persona: /api/ answers for it when there is no session, and
        behind IAP that would put one person's receipt on the persona
        everyone can view."""
        _sign_out()
        g._banko_nobody = True
        if request.path.startswith(_IAP_OWN_PAGES):
            return None
        if request.method in ('GET', 'HEAD') and not request.path.startswith(('/api/', '/cache-')):
            return redirect(url_for('login'))
        return jsonify({"error": "not_signed_in",
                        "detail": "Sign-in comes from your Google account here. Reload the page."}), 401

    out_of_reach_said = [float("-inf")]

    def _account_out_of_reach(exc: Exception):
        """The assertion is good and the account cannot be read: the database
        is away, or was just rebuilt. Not signed in as anyone, not signed
        out, and asked to try again. The class only goes to the log: the
        text of a database error carries the statement and its parameters."""
        if time.monotonic() - out_of_reach_said[0] > 60:     # every request of an outage would say it
            out_of_reach_said[0] = time.monotonic()
            _coach_log.getLogger("banko.web").warning(
                "the account of a signed-in member of staff could not be read (%s); such requests are asked to "
                "try again", exc.__class__.__name__)
        g._banko_nobody = True
        detail = "Banko cannot reach its database right now. Try again in a moment."
        if request.path.startswith(('/api/', '/cache-')) or request.method not in ('GET', 'HEAD'):
            return jsonify({"error": "unavailable", "detail": detail}), 503
        plain_page()
        return render_template("errors/warming.html", detail=detail, brand_name=config.brand_name), 503

    def _from_another_site() -> bool:
        """Whether a request that changes something was sent by another
        site's page. The session cookie is not what signs anyone in here.
        The proxy's assertion is, and a browser sends the proxy's cookie with
        a form another site submits, so SameSite on Banko's cookie guards
        nothing. Browsers say where a request came from in Sec-Fetch-Site,
        and older ones in Origin. A client that sends neither is no browser."""
        site = request.headers.get("Sec-Fetch-Site")
        if site is not None:
            return site.strip().lower() not in ("same-origin", "none")
        origin = request.headers.get("Origin")
        if origin is None:
            return False
        try:
            host = urlsplit(origin).netloc.lower()
        except ValueError:      # "https://[::1": not an address, so not this one
            return True
        forwarded = (request.headers.get("X-Forwarded-Host") or "").split(",")[0].strip().lower()
        return not host or host not in {request.host.lower(), forwarded}

    @app.after_request
    def _answered_for_nobody(response):
        # The API blueprints name the user they answered for, which is the
        # default persona when there is no session. A request turned away
        # above was answered for nobody, and must not say otherwise.
        if g.get("_banko_nobody"):
            response.headers.pop("X-Banko-User", None)
        if verifier.on:
            # Another site can put Banko in a frame, and the browser sends the
            # proxy's cookie for it: the person's own page loads there, and a
            # click they are tricked into is sent by Banko's own script. No
            # check on where a request came from sees that, so nothing may
            # frame Banko. (Without IAP a framed Banko is not signed in:
            # its own cookie is SameSite=Lax.)
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
        return response

    no_assertion_said = threading.Event()

    @app.before_request
    def _sign_in_from_iap():
        if not verifier.on or request.path.startswith(_IAP_EXEMPT):
            return None
        if request.method not in _READS and _from_another_site():
            g._banko_nobody = True
            return jsonify({"error": "cross_site", "detail": "That request did not come from this site."}), 403
        assertion = request.headers.get(iap.ASSERTION_HEADER)
        if not assertion and not no_assertion_said.is_set():
            # Said once: whoever set this up learns whether the proxy in front
            # passes the assertion on. Header names only, never a value.
            no_assertion_said.set()
            _coach_log.getLogger("banko.web").info(
                "IAP_AUDIENCE is set and a request came without the %s header, so it is not signed in. "
                "It carried: %s", iap.ASSERTION_HEADER, ", ".join(sorted(name.lower() for name in request.headers.keys())))
        who = verifier.identity(assertion)
        if who is None:
            return _not_signed_in()
        if request.path.startswith('/api/agents/'):
            abort(404)   # the 1.x feed lists every user's agent decisions, merchant and amount included
        try:
            user = _sign_in_staff(who)
        except Exception as exc:
            return _account_out_of_reach(exc)
        me = user["user_id"]
        g._banko_staff, g._banko_staff_identity = user, who
        if session.get("me") != me:      # someone else's cookie, or a first visit
            _sign_out()
            session["me"] = me
        if session.get("user_id") not in {me} | _persona_ids():   # yourself, or a persona you chose to view
            session["user_id"], session["username"] = me, user["username"]
        if staff.due(me):
            _note_visit(me)
        if request.method == 'GET' and not request.path.startswith(('/api/', '/cache-')):
            # A history that failed is started again by the next page, at
            # most once a minute. There is no starting over under a new name.
            from ..services.seeding import seeding_status
            if (seeding_status(me) or {}).get("state") == "failed" and staff.retry_due(me, now=time.monotonic()):
                app.extensions["banko_start_account"](user)
        return None

    @app.before_request
    def _set_request_scope():
        from ..utils.request_scope import set_user_scope
        g._banko_scope = set_user_scope(session.get('user_id') or config.coach_default_user_id)

    @app.teardown_request
    def _reset_request_scope(exc):
        from ..utils.request_scope import reset_user_scope
        token = g.pop('_banko_scope', None)
        if token is not None:
            reset_user_scope(token)

    @app.errorhandler(413)
    def too_large(error):
        if request.path == '/api/upload-receipt':
            msg = f'Receipts can be up to {config.max_upload_mb} MB'
        else:
            msg = 'Request body too large'
        return jsonify({'success': False, 'error': msg}), 413

    def _emit_seeding(user_id: str, done: int, total: int, state: str, to: str | None = None) -> None:
        """Seeding progress for one user, sent to the room of `to` (the
        person who started the job) or else of the user being seeded."""
        from .assistant_api import user_room
        socketio.emit("seeding", {"user_id": user_id, "done": done, "total": total, "state": state},
                      to=user_room(to or user_id))

    app.extensions["banko_emit_seeding"] = _emit_seeding

    # Personas seed in parallel; health shows their combined progress.
    persona_counts: dict[str, tuple[int, int]] = {}
    persona_counts_lock = threading.Lock()

    def _persona_progress(user_id: str, done: int, total: int, state: str) -> None:
        with persona_counts_lock:
            persona_counts[user_id] = (done, total)
            all_done = sum(d for d, _ in persona_counts.values())
            all_total = sum(t for _, t in persona_counts.values())
        if state == "running":
            readiness.set("persona_data", "running", f"seeding {all_done}/{all_total}")
        _emit_seeding(user_id, done, total, state)

    def _integrity(report) -> None:
        if report.skipped:
            readiness.set("integrity", "ready", f"skipped: {report.skipped}")
        elif report.drifted:
            readiness.set("integrity", "degraded", f"drift on {len(report.drifted)} of {report.accounts} accounts")
        else:
            readiness.set("integrity", "ready", f"0 drift across {report.accounts} accounts")

    integrity_started = threading.Event()   # the step runs again after a rebuilt database; the worker starts once

    def _persona_data_step() -> str:
        from ..services.integrity import IntegrityWorker
        if config.banko_skip_autosetup:
            # No seeding and no integrity sweeps: tests and --no-data runs.
            readiness.set("integrity", "ready", "skipped (BANKO_SKIP_AUTOSETUP)")
            return "skipped (BANKO_SKIP_AUTOSETUP)"
        try:
            if catalog_error:
                raise CatalogError(catalog_error)
            readiness.wait_for("personas", timeout=600)
            from ..services.seeding import seed_personas
            written = seed_personas(config.database_url, on_progress=_persona_progress)
            return ", ".join(f"{name} +{n}" for name, n in written.items())
        finally:
            if not integrity_started.is_set():
                integrity_started.set()
                IntegrityWorker(url=config.database_url, stop=warmup_stop, on_report=_integrity).start()

    def _assistant_step() -> str:
        # Builds the checkpointer once: the checkpoint tables on a first
        # boot, a no-op afterwards, so the first question never pays for it.
        if config.banko_skip_autosetup:
            return "skipped (BANKO_SKIP_AUTOSETUP)"
        if not readiness.wait_for("schema", timeout=600):
            raise RuntimeError("the schema is not ready yet; the checkpointer builds on the first question")
        from ..assistant.checkpoint import get_saver
        get_saver()
        return "checkpointer ready"

    def _checkpoint_ttl_step() -> str:
        # Row-level TTL on the checkpoint tables. On a first boot, and once
        # after the move to langchain-cockroachdb 0.6, the run pauses TTL and
        # waits about 15 seconds for other savers, so it has a step of its
        # own: the checkpointer is in use meanwhile and nothing waits here.
        if config.banko_skip_autosetup:
            return "skipped (BANKO_SKIP_AUTOSETUP)"
        if not readiness.is_ready("assistant"):
            raise RuntimeError("the checkpointer is not ready; the next boot tries again")
        from ..assistant.checkpoint import keep_ttl
        try:
            return keep_ttl()
        except Exception as e:
            # Class name only: the message could name a host. The log has the rest.
            boot_log.warning("checkpoint TTL: the run did not finish; the next boot tries again", exc_info=True)
            raise RuntimeError(f"the run did not finish ({e.__class__.__name__}); the next boot tries again") from None

    def _emit_welcome_signal(user: dict) -> None:
        """Hand the coach a welcome signal matched to the user's spending
        style, in this process, the way the Simulate buttons do.

        It used to be posted to this server's own webhook, at the address the
        sign-up request came in on. Behind a proxy with a sign-in in front
        that is the public address: the post never arrived, and the nudge was
        lost without a word. Called on the seeding thread, after that request
        is gone."""
        sig_type, severity, payload = {
            "subscriber": ("recurring_drift", "info",
                           {"subscription": "Netflix", "old_amount": 15.99,
                            "new_amount": 22.99, "pct_change": 0.44,
                            "merchant_id": str(uuid.uuid4())}),
        }.get(user["spending_style"],
              ("budget_threshold", "info",
               {"category": "dining", "pct_used": 0.55,
                "monthly_budget": 400.0, "spent_so_far": 220.0,
                "days_remaining": 12}))
        try:
            app.extensions["banko_coach"]["submit"](Signal.from_dict({
                "signal_id": str(uuid.uuid4()), "user_id": user["user_id"],
                "signal_type": sig_type, "severity": severity, "payload": payload,
                "idempotency_key": f"welcome:{user['user_id']}"}))
        except Exception as exc:
            if verifier.on:
                _coach_log.getLogger("banko.coach").warning(
                    "the welcome nudge for account %s was not queued (%s)", user["user_id"], exc.__class__.__name__)
            else:
                _coach_log.getLogger("banko.coach").warning(
                    "the welcome nudge for %s was not queued", user["username"], exc_info=True)

    def _login_page(**context):
        """The sign-in page: the catalog personas that exist, as one-click
        cards, and create your own with the catalog's spending styles."""
        personas = get_profiles([p.user_id for p in get_catalog().personas])
        brand = {"name": config.brand_name, "accent": config.brand_accent}
        return render_template("auth/login.html", personas=personas, styles=sorted(get_catalog().profiles),
                               brand=brand, theme=config.ui_theme, **context)

    def _view_as_page():
        """Where the username page was, behind IAP: the personas to view, and
        the way back to your own account. Without a valid assertion, a plain
        word that sign-in comes from the Google account, and no form."""
        brand = {"name": config.brand_name, "accent": config.brand_accent}
        me = g.get("_banko_staff")
        personas = get_profiles([p.user_id for p in get_catalog().personas]) if me else []
        return render_template("auth/login.html", iap=True, me=me, viewing=session.get("user_id"),
                               personas=personas, styles=[], brand=brand, theme=config.ui_theme)

    @app.route('/view-as', methods=['POST'])
    def view_as():
        """Look at a persona's money, or go back to your own. Only behind
        IAP, only for the person the assertion names, and only the catalog's
        personas: a name is never typed into an identity."""
        if not verifier.on:
            abort(404)
        me = g.get("_banko_staff")
        if me is None:
            return redirect(url_for('login'))
        who = request.form.get('who', '').strip().lower()
        if who == 'me':
            session['user_id'], session['username'] = me["user_id"], me["username"]
            return redirect(url_for('pages.dashboard'))
        persona = next((p for p in get_profiles(sorted(_persona_ids())) if p["username"].lower() == who), None)
        if persona is None:
            flash('Pick one of the personas.', 'error')
            return redirect(url_for('login'))
        session['user_id'], session['username'] = persona["user_id"], persona["username"]
        session.pop('thread_id', None)
        return redirect(url_for('pages.dashboard'))

    @app.route('/login', methods=['GET', 'POST'])
    def login():
        """Login for known users, reveal signup for unknown usernames."""
        if verifier.on:
            # IAP owns identity: a posted username is not one.
            if request.method == 'POST':
                return redirect(url_for('pages.dashboard') if g.get("_banko_staff") else url_for('login'))
            return _view_as_page()
        if request.method == 'POST':
            username = request.form.get('username', '').strip()
            if not username:
                flash('Username required', 'error')
                return _login_page(regions=[])

            um = UserManager(config.database_url)
            user = um.get_by_username(username)
            if user and staff.made_by_sign_in(user["user_id"], url=config.database_url):
                # IAP_AUDIENCE was set once and is not now, by choice or by a
                # typo. The accounts it made are people's own, and a name
                # with no password must not open one.
                flash('That account belongs to someone who signs in with their Google account. '
                      'It cannot be opened by name.', 'error')
                return _login_page(regions=[])
            if user:
                session['user_id'] = user["user_id"]
                session['username'] = user["username"]
                return redirect(url_for('pages.dashboard'))

            # Offer only regions the database has: an operator-configured
            # database can carry fewer regions than the cluster, and rows
            # can never pin to a region outside its enum.
            regions = detect_database_regions(config.database_url)
            return _login_page(username=username,
                               regions=regions, show_signup=True)

        return _login_page(regions=[])

    def _start_account(new_user: dict) -> None:
        """Seed a new account's history in the background, then hand the
        coach its welcome signal. The getting-ready card covers the wait."""
        def _seed_then_welcome() -> None:
            from ..services.seeding import SIGNUP_BATCH_SIZE, seed_user
            try:
                # Small batches, so the person watching sees the count move.
                seed_user(new_user["user_id"], on_progress=_emit_seeding, batch_size=SIGNUP_BATCH_SIZE)
                _emit_welcome_signal(new_user)
            except Exception as exc:
                if verifier.on:
                    # The username is the local part of someone's address, and a
                    # database error's text carries its parameters: neither is logged.
                    boot_log.warning("the history of account %s did not finish (%s); the next page it opens tries "
                                     "again", new_user["user_id"], exc.__class__.__name__)
                else:
                    print(f"⚠️  seeding {new_user['username']} failed: {exc}")
        threading.Thread(target=_seed_then_welcome, daemon=True, name=f"seed-{new_user['username']}").start()

    app.extensions["banko_start_account"] = _start_account

    @app.route('/signup', methods=['POST'])
    def signup():
        """Create user, seed history, emit welcome signal, log in."""
        if verifier.on:
            # IAP owns identity, and makes the account itself.
            return redirect(url_for('pages.dashboard') if g.get("_banko_staff") else url_for('login'))
        username = request.form.get('username', '').strip()
        spending_style = request.form.get('spending_style', '').strip()
        home_region = request.form.get('home_region', None)

        # Bound the username: it lands in headers, session cookies, and
        # SQL parameters on every page, so no novels and no control bytes.
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,32}", username):
            flash('Usernames are 1-32 characters: letters, digits, '
                  'dot, dash, underscore.', 'error')
            return _login_page(username='',
                               regions=detect_database_regions(config.database_url),
                               show_signup=True)
        # The load simulator's customers own the load- names: it moves their
        # money and Clear load customers deletes them.
        if username.lower().startswith(LOAD_PREFIX):
            flash(f'Usernames starting with "{LOAD_PREFIX}" are reserved for the load simulator.', 'error')
            return _login_page(username='',
                               regions=detect_database_regions(config.database_url),
                               show_signup=True)

        allowed_styles = sorted(get_catalog().profiles)
        if spending_style not in allowed_styles:
            flash(f'Invalid spending style. Choose from: {", ".join(allowed_styles)}', 'error')
            return _login_page(username=username,
                               regions=detect_database_regions(config.database_url),
                               show_signup=True)

        # Only accept a region the database actually has; the cluster can
        # know regions the database's enum does not, and anything else
        # (including any value on a single-region deployment) is dropped so
        # a crafted form post can never poison home_region.
        if home_region and home_region not in detect_database_regions(config.database_url):
            home_region = None

        um = UserManager(config.database_url)

        # A taken username is a sign-in, not an error: never touch the
        # existing account from the signup path.
        if um.get_by_username(username):
            flash(f'"{username}" already exists. Sign in below to continue.', 'info')
            return _login_page(username=username,
                               regions=detect_database_regions(config.database_url))

        user = None
        try:
            user = um.create(username, spending_style, home_region, demo_user=True)
            app.extensions["banko_start_account"](user)

            session['user_id'] = user["user_id"]
            session['username'] = user["username"]
            return redirect(url_for('pages.dashboard'))
        except Exception as e:
            # Roll back only what this request created, including any
            # partially seeded history, so a failure never orphans rows
            # and a create-time race never deletes someone else's account.
            if user is not None:
                try:
                    with um.engine.connect() as conn:
                        conn.execute(text("DELETE FROM expenses WHERE user_id = :uid"),
                                     {"uid": user["user_id"]})
                        conn.commit()
                except Exception as cleanup_err:
                    print(f"signup rollback: expense cleanup failed: {cleanup_err}")
                um.delete_by_username(username)
            print(f"signup failed: {e}")
            flash(f'Signup failed. {NEUTRAL_FAILED}', 'error')
            return _login_page(username=username,
                               regions=detect_database_regions(config.database_url),
                               show_signup=True)

    def current_demo_user() -> str:
        """The session persona, falling back to the coach default so API
        callers without a session still get scoped, sensible answers."""
        return session.get('user_id') or config.coach_default_user_id

    # UI pages require a persona so it is always clear whose data is on
    # screen. APIs, the CDC webhook, and health endpoints keep the default
    # persona fallback so curl demos and the pipeline never need a session.
    _SESSION_EXEMPT_PREFIXES = (
        '/login', '/logout', '/static/', '/api/', '/health', '/cache-stats',
        '/cache-cleanup', '/socket.io', '/favicon',
    )

    @app.before_request
    def _require_persona_for_pages():
        if request.method != 'GET':
            return None
        path = request.path
        if any(path.startswith(p) for p in _SESSION_EXEMPT_PREFIXES):
            return None
        if not session.get('user_id'):
            return redirect(url_for('login'))
        try:
            profile = signed_in_profile()
        except Exception as e:
            # A database blip must not sign anyone out: the page renders, or
            # fails into the error page, on its own.
            _coach_log.getLogger("banko.web").warning(
                "profile lookup failed (%s); serving the page without signing out", e.__class__.__name__)
            return None
        if profile is None:
            me = g.get("_banko_staff")
            if me is not None:
                # Behind IAP the account is the person's own, or a persona
                # they chose. Gone (it was idle for too long, or the database
                # was rebuilt): make it again and go on with this page. The
                # sign-in page could not sign them in.
                staff.forget(me["user_id"])
                try:
                    again = _sign_in_staff(g._banko_staff_identity)
                except Exception as exc:
                    return _account_out_of_reach(exc)
                g._banko_staff = again
                session['user_id'], session['username'] = again["user_id"], again["username"]
                session.pop('thread_id', None)
                g.pop("_banko_profile", None)   # read once per request: read it again, it exists now
                return None
            # The user is gone (an expired demo user, a rebuilt cluster) but
            # the browser kept its cookie: start over at the persona picker.
            for key in ('user_id', 'username', 'thread_id'):
                session.pop(key, None)
            return redirect(url_for('login'))
        return None

    @app.route('/logout')
    def logout():
        """Back to the persona picker."""
        if verifier.on:
            return redirect(url_for('login'))   # nobody signs out of Google here: this is the view-as page
        session.pop('user_id', None)
        session.pop('username', None)
        user_manager.logout_user()
        return redirect(url_for('login'))

    @app.route('/api/search', methods=['POST'])
    def api_search():
        """API endpoint for expense search."""
        try:
            data = request.get_json()
            query = data.get('query', '')
            limit = data.get('limit', 10)
            threshold = data.get('threshold', 0.7)
            # Use original simple logic - no user filtering
            results = search_engine.search_expenses(
                query=query,
                user_id=current_demo_user(),
                limit=limit,
                threshold=threshold
            )
            
            # Convert to serializable format
            search_results = []
            for result in results:
                search_results.append({
                    'expense_id': result.expense_id,
                    'user_id': result.user_id,
                    'description': result.description,
                    'merchant': result.merchant,
                    'amount': result.amount,
                    'date': result.date,
                    'similarity_score': result.similarity_score,
                    'metadata': result.metadata
                })
            
            return jsonify({
                'success': True,
                'results': search_results,
                'query': query,
                'user_id': None
            })
            
        except ModelWarmingUp:
            raise
        except Exception as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 500
    
    @app.route('/api/rag', methods=['POST'])
    def api_rag():
        """Ask the assistant without the page (curl demos): the same graph as
        the chat page, on this session's thread."""
        try:
            data = request.get_json(silent=True) or {}
            query = str(data.get('query', '')).strip()
            if not query:
                return jsonify({'success': False, 'error': 'query is required'}), 400
            language = data.get('language', 'en')
            code = language if language in ('en-US', 'es-ES', 'fr-FR', 'de-DE', 'it-IT', 'pt-PT', 'ja-JP',
                                            'ko-KR', 'zh-CN', 'hi-IN') else None
            from ..assistant import answers
            from ..assistant.graph import run_turn
            from .assistant_api import _chat
            from .shell import person_settings
            out = run_turn(current_demo_user(), _turn_thread(), query, language_code=code, chat=_chat(),
                           prefs=person_settings())
            # The identity the persona shows, as this endpoint always reported it.
            shown = _shown()
            return jsonify({'success': True, 'response': answers.strip_citations(out['answer']),
                            'sources': out['citations'],
                            'metadata': {'route': (out.get('route') or {}).get('kind'), 'cached': out['cached'],
                                         'region': (out.get('meta') or {}).get('region'),
                                         'provider': shown.provider, 'model': shown.model}})
        except ModelWarmingUp:
            raise
        except Exception as e:
            print(f"RAG error: {e}")
            return jsonify({'success': False, 'error': neutral_error(e)}), 500
    
    
    @app.route('/api/user-summary')
    def api_user_summary():
        """API endpoint for user spending summary. Served with a follower
        read: totals tolerate a few seconds of staleness."""
        try:
            # The old is_logged_in() died with the persona-era auth stub;
            # session scoping works like every other API route now.
            user_id = current_demo_user()
            summary = search_engine.get_user_spending_summary(user_id)
            
            return jsonify({
                'success': True,
                'summary': summary
            })
            
        except Exception as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 500
    
    @app.route('/api/ai-providers')
    def api_ai_providers():
        """API endpoint for available AI providers."""
        try:
            providers = AIProviderFactory.get_available_providers()
            current_provider = _shown().provider

            return jsonify({
                'success': True,
                'providers': providers,
                'current': current_provider
            })
            
        except Exception as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 500
    
    @app.route('/api/models')
    def api_models():
        """API endpoint for available models for current provider."""
        try:
            if not ai_provider:
                return jsonify({
                    'success': False,
                    'error': 'AI provider not available'
                }), 500

            shown = _shown()
            listed = display_models(config, None) if config.ai_display_provider else None
            models = listed or display_models(config, ai_provider.get_available_models())
            return jsonify({'success': True, 'models': models, 'current': shown.model, 'provider': shown.provider})

        except Exception as e:
            print(f"model list failed: {e}")
            return jsonify({
                'success': False,
                'error': neutral_error(e)
            }), 500
    
    @app.route('/api/models', methods=['POST'])
    def api_set_model():
        """API endpoint for switching models."""
        try:
            if not ai_provider:
                return jsonify({
                    'success': False,
                    'error': 'AI provider not available'
                }), 500

            data = request.get_json()
            model = data.get('model')

            if not model:
                return jsonify({
                    'success': False,
                    'error': 'Model name is required'
                }), 400

        except Exception as e:
            print(f"model switch failed: {e}")
            return jsonify({
                'success': False,
                'error': neutral_error(e)
            }), 500

        payload, status = _switch_model(model)
        return jsonify(payload), status

    def _db_ping() -> str | None:
        """None when the database answers, otherwise the error."""
        try:
            with get_engine(config.database_url).connect() as conn:
                conn.execute(text("SELECT 1"))
            return None
        except Exception as e:
            return f"database unreachable: {e.__class__.__name__}"

    @app.route('/api/health')
    def api_health():
        """Cheap health: database ping plus warm-up state. Pass ?refresh=1 to
        re-test the AI provider now."""
        if request.args.get("refresh") == "1":
            try:
                readiness.set("ai_provider", "ready", _provider_step(narrate=False))
            except Exception as e:
                readiness.set("ai_provider", "failed", str(e))
        db_error = _db_ping()
        db_ok = db_error is None
        snap = readiness.snapshot()
        provider_state = snap.get("ai_provider", {}).get("state", "unknown")
        body = {
            'success': db_ok,
            'database': 'connected' if db_ok else 'unreachable',
            'ai_provider': 'connected' if provider_state == 'ready' else provider_state,
            'ai_service': _shown().provider,
            'current_model': _shown().model,
            'ai_provider_available': ai_provider is not None,
            # components are engineer-facing (carry the actual provider by design); the dashboard doesn't render them
            'components': snap,
            'display': {'provider': _shown().provider, 'model': _shown().model},
            'actual': {'provider': _actual().provider, 'model': _actual().model},
        }
        if db_error:
            body['error'] = db_error
        return jsonify(body), (200 if db_ok else 503)

    @app.route('/api/health/live')
    def health_live():
        return jsonify({'status': 'alive'}), 200

    @app.route('/api/health/ready')
    def health_ready():
        ready = _gate_ready()
        snap = readiness.snapshot()
        return jsonify({'ready': ready, **{name: snap.get(name) for name in _GATE}}), (200 if ready else 503)

    @app.route('/api/upload-receipt', methods=['POST'])
    def upload_receipt():
        """The chat page's receipt upload: the assistant's receipt pipeline,
        answered in the shape the page reads. The receipt becomes the active
        receipt of the session's thread, so the next question can ask about it."""
        from pathlib import Path

        from ..assistant.graph import set_active_receipt
        from ..services import receipts as receipt_service
        from .assistant_api import _activity
        file = request.files.get('receipt')
        if file is None or file.filename == '':
            return jsonify({'success': False, 'error': 'No receipt file provided'}), 400
        suffix = Path(file.filename).suffix.lower()
        if suffix not in receipt_service.ALLOWED_TYPES:
            return jsonify({'success': False, 'error': 'Upload a receipt image or PDF'}), 400
        handle = tempfile.NamedTemporaryFile(prefix="banko_receipt_", suffix=suffix, delete=False)
        handle.close()
        try:
            file.save(handle.name)
            hooks = receipt_service.default_hooks(getattr(ai_provider, 'current_model', None))
            checks: dict[str, str] = {}
            final: dict = {}
            for event in receipt_service.process_receipt(current_demo_user(), handle.name, file.filename,
                                                         hooks=hooks):
                if event['type'] == 'step' and event['status'] != 'start':
                    checks[event['step']] = event['detail']
                    # The same line the assistant's receipt route sends, to this user's room only.
                    _activity({'fraud': 'fraud', 'budget': 'budget'}.get(event['step'], 'receipt'),
                              'completed' if event['status'] == 'done' else event['status'],
                              f"{event['step']}: {event['detail']}", current_demo_user())
                elif event['type'] in ('receipt', 'error'):
                    final = event
            if final.get('type') != 'receipt':
                message = final.get('message') or NEUTRAL_FAILED
                status = 422 if message in (receipt_service.TEMPLATE_ECHO, receipt_service.INVALID) else 500
                return jsonify({'success': False, 'error': message}), status
            try:
                set_active_receipt(_turn_thread(), {k: final.get(k) for k in (
                    'document_id', 'merchant', 'amount', 'date', 'category', 'items', 'expense_id')})
            except Exception as e:
                # The purchase has posted by now: report it, just without a follow-up thread.
                print(f"⚠️  Receipt {final.get('document_id')} posted but not attached to the chat: {e}")
            duplicate = final.get('status') == 'duplicate'
            return jsonify({
                'success': True, 'merchant': final.get('merchant'), 'amount': f"{float(final.get('amount') or 0):.2f}",
                'category': final.get('category'), 'date': final.get('date'), 'items': final.get('items') or [],
                'expense_id': final.get('expense_id'), 'document_id': final.get('document_id'),
                # A duplicate posts nothing, so its checks never run; the card says why instead.
                'fraud_status': checks.get('fraud') or (f"Duplicate: {checks.get('duplicate')}" if duplicate
                                                        else 'Not checked'),
                'budget_impact': checks.get('budget') or (checks.get('post') if duplicate else 'Not checked'),
                'duplicate': duplicate,
                'message': ('Duplicate receipt, nothing posted' if duplicate
                            else 'Receipt processed by Receipt, Fraud, and Budget agents')})
        except Exception as e:
            from werkzeug.exceptions import HTTPException
            if isinstance(e, HTTPException):
                raise
            print(f"❌ Receipt upload error: {e}")
            return jsonify({'success': False, 'error': NEUTRAL_FAILED}), 500
        finally:
            try:
                os.remove(handle.name)
            except OSError:
                pass
    
    @app.route('/banko', methods=['GET', 'POST'])
    def chat():
        """The old chat page; the assistant lives at /assistant now."""
        return redirect('/assistant', code=303)

    def _session_thread() -> str:
        """The chat page's thread: one per browser session and user."""
        from ..services import threads as thread_service
        user_id = current_demo_user()
        tid = session.get('thread_id')
        if not tid or thread_service.get_thread(user_id, tid) is None:
            tid = thread_service.create_thread(user_id)['thread_id']
            session['thread_id'] = tid
        return tid

    def _turn_thread() -> str:
        """A signed-in browser keeps its session's thread. Calls without a
        signed-in session share one stable thread per user, so curl demos
        never open a new thread per request."""
        if session.get('user_id'):
            return _session_thread()
        return api_thread_id(current_demo_user())

    # Old page links land on their new homes.
    _MOVED = {"/home": "/", "/benefits": "/", "/savings": "/accounts", "/wallet": "/accounts",
              "/credit-card": "/accounts", "/statements": "/accounts", "/data-generator": "/settings#data"}
    for _old, _new in _MOVED.items():
        app.add_url_rule(_old, endpoint="moved_" + _old.strip("/").replace("-", "_"),
                         view_func=lambda _new=_new: redirect(_new))

    @app.route('/cache-stats')
    def cache_stats():
        """Endpoint to view cache performance statistics"""
        if not cache_manager:
            return {'error': 'Cache manager not available'}, 503
        
        try:
            stats = cache_manager.get_cache_stats(hours=24)
            
            # Calculate overall hit rate
            total_requests = 0
            total_hits = 0
            
            for cache_type, cache_stats in stats.items():
                if cache_type != 'total_tokens_saved':
                    total_requests += cache_stats.get('hits', 0) + cache_stats.get('misses', 0)
                    total_hits += cache_stats.get('hits', 0)
            
            overall_hit_rate = (total_hits / total_requests) if total_requests > 0 else 0
            
            return {
                'success': True,
                'cache_enabled': True,
                'overall_hit_rate': overall_hit_rate,
                'total_requests': total_requests,
                'total_hits': total_hits,
                'total_tokens_saved': stats.get('total_tokens_saved', 0),
                'cache_details': stats
            }
        except Exception as e:
            return {'error': f'Failed to get cache stats: {str(e)}'}, 500

    @app.route('/cache-cleanup', methods=['POST'])
    def cache_cleanup():
        """Endpoint to manually trigger cache cleanup"""
        if not cache_manager:
            return {'error': 'Cache manager not available'}, 503
        
        try:
            cache_manager.cleanup_expired_cache()
            return {'message': 'Cache cleanup completed successfully'}
        except Exception as e:
            return {'error': f'Cache cleanup failed: {str(e)}'}, 500

    # Initialize SocketIO for real-time updates (needed before data generator routes)
    origins = [o.strip() for o in config.socketio_cors_origins.split(",") if o.strip()]
    socketio = SocketIO(app, cors_allowed_origins=origins or None, async_mode='threading')
    app.socketio = socketio

    # --- Coach v1 webhook receiver ---------------------------------------
    coach_log = _coach_log.getLogger("banko.coach.webhook")

    def _verify_signature(body: bytes, header_sig: str | None) -> bool:
        secret = get_config().cdc_webhook_hmac_secret
        if not secret:
            coach_log.warning("CDC_WEBHOOK_HMAC_SECRET not set; rejecting all "
                              "incoming webhooks")
            return False
        if not header_sig:
            return False
        expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, header_sig)

    def _socketio_emitter(event: str, payload: dict, room: str | None = None):
        if room:
            app.socketio.emit(event, payload, to=room)
        else:
            app.socketio.emit(event, payload)

    coach_handler_lock = threading.Lock()

    def _get_coach_handler() -> SignalHandler:
        """The app's one coach handler. One, because it keeps what it knows
        about a signal (how often it was tried, a claim it could not
        release), and the webhook, the Kafka consumer and the boot replay
        have to know the same. The last two ask for it in the same moment
        at boot, and without the lock each built its own."""
        handler = getattr(app, "_coach_handler", None)
        if handler is not None:
            return handler
        with coach_handler_lock:
            handler = getattr(app, "_coach_handler", None)
            if handler is not None:
                return handler
            from ..coach import agent as coach_agent
            cfg = get_config()
            db_url = get_database_url()
            agent = coach_agent.CoachAgent(
                database_url=db_url,
                llm_invoker=coach_agent.default_llm_invoker,
                provider_name=cfg.ai_service,
                max_steps=cfg.coach_agent_max_steps,
            )
            handler = SignalHandler(
                coach=agent,
                emitter=type("E", (), {"emit": staticmethod(_socketio_emitter)})(),
                database_url=db_url,
                socketio_room_prefix=cfg.coach_socketio_room_prefix,
            )
            app._coach_handler = handler
            return handler

    def _maybe_start_kafka_consumer() -> None:
        """Start the flag-gated Kafka transport in a daemon thread. The
        webhook stays active either way; both transports share the handler,
        so idempotency dedups any event that arrives twice."""
        cfg = get_config()
        if not cfg.coach_kafka_enabled:
            return
        if getattr(app, "_coach_kafka_thread", None) is not None:
            return
        import threading

        bootstrap = cfg.kafka_bootstrap_servers
        topic = cfg.coach_kafka_topic
        # degraded, not running: kafka-python can take about 30 s to give
        # up on a missing broker, and the ready line must not wait for it.
        readiness.set("kafka", "degraded", f"connecting to {bootstrap}; webhook active")

        def _connect_and_run() -> None:
            # Kafka is an optional transport; an unreachable broker must
            # not take the app down, and starting the broker after the app
            # should just work. Keep retrying with backoff until the
            # brokers appear, then hand off to the consumer loop (which
            # handles reconnects itself once established).
            from ..coach.kafka_consumer import build_production_consumer
            delay, attempt = 5, 0
            while True:
                try:
                    consumer = build_production_consumer(
                        handler=_get_coach_handler(),
                        bootstrap_servers=bootstrap,
                        topic=topic,
                    )
                    break
                except Exception as e:
                    attempt += 1
                    readiness.set("kafka", "degraded",
                                  f"retrying: brokers unreachable at {bootstrap}; webhook active")
                    if attempt == 1 or attempt % 10 == 0:
                        print(f"⚠️  Coach Kafka brokers unreachable at "
                              f"{bootstrap} ({e}); retrying every {delay}s. "
                              f"The webhook transport remains active.", flush=True)
                    if warmup_stop.wait(delay):
                        readiness.set("kafka", "failed", "warm-up stopped")
                        return
                    delay = min(delay * 2, 30)
            readiness.set("kafka", "ready", f"connected (topic={topic})")
            print(f"📡 Coach Kafka consumer started (topic={topic}, "
                  f"brokers={bootstrap})", flush=True)
            consumer.run_forever()

        t = threading.Thread(target=_connect_and_run,
                             name="coach-kafka-consumer", daemon=True)
        t.start()
        app._coach_kafka_thread = t

    def _replay_stranded_on_boot() -> None:
        """A process dying mid nudge leaves its signal claimed with no
        nudge to show. Recover in the background so a demo-box restart
        never eats a welcome nudge."""
        try:
            from ..coach.handler import replay_stranded_signals
            # Only claims older than this process: the transports are live
            # by now, and a claim one of them just took is no stranded one.
            n = replay_stranded_signals(_get_coach_handler(),
                                        config.database_url,
                                        uptime_seconds=time.monotonic() - process_started)
            if n:
                print(f"🔁 replayed {n} stranded coach signal(s) from "
                      f"before the last restart", flush=True)
        except Exception as e:
            print(f"stranded-signal replay skipped: {e}", flush=True)

    def _claim_signal(sig) -> bool:
        """Atomically claim a signal for processing by inserting its row
        into spending_signals. Returns True if this call claimed it
        (i.e. this is the first time we're seeing this idempotency_key),
        False if a previous call already claimed it (replay).

        This makes the webhook safely re-postable: the pipeline can fire
        the same envelope twice without producing duplicate nudges."""
        from sqlalchemy.exc import IntegrityError

        from banko_ai.db.regions import regional_tables_ready
        from banko_ai.web.auth import resolve_user_region as _resolve_region

        from ..db.engine import get_engine
        eng = get_engine(get_database_url())
        try:
            with eng.begin() as conn:
                cols = ["signal_id", "user_id", "signal_type", "severity",
                        "payload", "idempotency_key"]
                placeholders = [":sid", ":uid", ":stype", ":sev",
                               "CAST(:pl AS JSONB)", ":ik"]
                params = {
                    "sid": sig.signal_id,
                    "uid": sig.user_id,
                    "stype": sig.signal_type.value,
                    "sev": sig.severity,
                    "pl": json.dumps(sig.payload),
                    "ik": sig.idempotency_key,
                }

                if regional_tables_ready(get_database_url()):
                    user_region = _resolve_region(sig.user_id, get_database_url())
                    if user_region:
                        cols.append("crdb_region")
                        placeholders.append(":region")
                        params["region"] = user_region

                sql = f"""
                    INSERT INTO spending_signals ({", ".join(cols)})
                    VALUES ({", ".join(placeholders)})
                    ON CONFLICT (idempotency_key) DO NOTHING
                    RETURNING signal_id
                """
                row = conn.execute(text(sql), params).fetchone()
            return row is not None
        except IntegrityError:
            # PK collision on signal_id (or any other unique constraint):
            # the signal already exists, so this is a replay.
            return False

    # The signals this process has handed to the coach and that are not
    # finished, by idempotency key.
    in_flight: set[str] = set()
    in_flight_lock = threading.Lock()

    def _process_in_background(handler, sig):
        try:
            # Tried again after a pause: a signal banko raises itself (the
            # welcome nudge, the Simulate buttons) has no sender to post it
            # again, and one failed statement used to be the end of it. The
            # handler rations the tries, and only a database that is away
            # is waited for.
            handle_until_done(handler, sig)
        except Exception:
            coach_log.exception("background handler failed",
                                extra={"signal_id": sig.signal_id})
        finally:
            with in_flight_lock:
                in_flight.discard(sig.idempotency_key)

    def _hand_to_coach(sig) -> None:
        with in_flight_lock:
            in_flight.add(sig.idempotency_key)
        try:
            app.socketio.start_background_task(_process_in_background, _get_coach_handler(), sig)
        except BaseException:
            # No task, so nothing takes the mark off again: left on, every
            # later post of the signal was answered "replayed".
            with in_flight_lock:
                in_flight.discard(sig.idempotency_key)
            raise

    def _waiting_row(sig):
        """The signal as the table holds it, when its row was already there
        and nobody has handled it: a sender that reads spending_signals for
        such rows and posts them, or a signal posted again after its nudge
        failed (the handler releases the claim for exactly that). Every row
        that was already there used to be answered "replayed", so neither
        ever reached the coach. None when the row is claimed, is gone, is
        with the coach in this process right now, or is one the coach
        passes over: one it has given up on, or a load customer's (a sender
        that posts every unhandled row on every round must not buy two
        model calls a round for the first, nor a task a round for the
        second, whose rows stay unclaimed for good). The handler's own
        claim still decides who writes the nudge. A read that fails is
        raised: taken as "handled", a row nobody had handled was answered
        "replayed", and a sender that posts once never sent it again. A
        row that is no signal the coach can read (edited by hand) is not a
        failed read: there is nothing to hand on, and raised it was a 503
        for every post of it, with the signals behind it never reached."""
        with in_flight_lock:
            if sig.idempotency_key in in_flight:
                return None
        from ..db.engine import get_engine
        with get_engine(get_database_url()).connect() as conn:
            row = conn.execute(text(
                "SELECT signal_id, user_id, signal_type, severity, payload, idempotency_key "
                "FROM spending_signals WHERE idempotency_key = :k AND consumed_at IS NULL"),
                {"k": sig.idempotency_key}).fetchone()
        if row is None:
            return None
        try:
            waiting = Signal.from_dict({"signal_id": str(row[0]), "user_id": str(row[1]), "signal_type": row[2],
                                        "severity": row[3], "payload": row[4], "idempotency_key": row[5]})
        except SignalParseError as e:
            coach_log.warning("the row stored for a posted signal is no signal the coach can read (%s); passed over",
                              e, extra={"signal_id": str(row[0])})
            return None
        return None if _get_coach_handler().passes_over(waiting) else waiting

    def _submit_signal(sig) -> bool:
        """The webhook's path for one signal: claim it, then let the real
        coach agent handle it in the background."""
        if not _claim_signal(sig):
            return False
        _hand_to_coach(sig)
        return True

    app.extensions["banko_coach"] = {"submit": _submit_signal, "handler": _get_coach_handler}

    @app.route("/api/cdc/signals", methods=["POST"])
    def cdc_signals_webhook():
        body = request.get_data() or b""
        sig_header = request.headers.get("X-Banko-Signature")
        if not _verify_signature(body, sig_header):
            return jsonify({"error": "invalid signature"}), 401

        try:
            envelope = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:  # the last: nested too deep to read
            return jsonify({"error": "malformed payload", "detail": str(e)}), 400

        try:
            signals = parse_changefeed_envelope(envelope)
        except SignalParseError as e:
            return jsonify({"error": "invalid signal", "detail": str(e)}), 400

        if not signals:
            return jsonify({"status": "no_op",
                            "reason": "envelope contained no inserts"}), 200

        queued_ids = []
        replayed_ids = []
        for sig in signals:
            try:
                waiting = sig if _claim_signal(sig) else _waiting_row(sig)
                if waiting is not None:
                    _hand_to_coach(waiting)
            except DataError as e:
                # A value the database will never take: the sender's to fix.
                coach_log.warning("a posted signal was refused by the database",
                                  extra={"signal_id": sig.signal_id}, exc_info=True)
                return jsonify({"error": "invalid signal", "detail": str(getattr(e, "orig", e)),
                                "signal_id": sig.signal_id}), 400
            except Exception:
                # The row could not be written or read, or its task could
                # not be started: the coach has nothing of it. It used to
                # be answered 202 (or "replayed") all the same, and the
                # sender, told so, never sent it again.
                coach_log.exception("a posted signal could not be taken; answering 503 so it is sent again",
                                    extra={"signal_id": sig.signal_id})
                unavailable = jsonify({"error": "unavailable",
                                       "detail": "the signal could not be stored; send the envelope again",
                                       "queued_signal_ids": queued_ids, "replayed_signal_ids": replayed_ids})
                unavailable.headers["Retry-After"] = "5"
                return unavailable, 503
            (replayed_ids if waiting is None else queued_ids).append(sig.signal_id)

        if not queued_ids and replayed_ids:
            payload = {"status": "replayed", "replayed": True,
                       "replayed_signal_ids": replayed_ids}
            if len(replayed_ids) == 1:
                payload["signal_id"] = replayed_ids[0]
            return jsonify(payload), 200

        return jsonify({"status": "queued",
                        "queued_signal_ids": queued_ids,
                        "replayed_signal_ids": replayed_ids}), 202

    # --- Coach v1 UI + REST ----------------------------------------------
    @app.route("/api/coach/nudges", methods=["GET"])
    def coach_list_nudges():

        from ..config.settings import get_config
        cfg = get_config()
        # Never a user id from the query: /api/ enforces no sign-in, so that
        # would list anyone's nudges.
        user_id = session.get("user_id") or cfg.coach_default_user_id
        try:
            limit = max(1, min(int(request.args.get("limit", "20")), 100))
        except ValueError:
            limit = 20
        db_url = get_database_url()
        from ..db.engine import get_engine
        eng = get_engine(db_url)
        with eng.connect() as conn:
            rows = conn.execute(text("""
                SELECT n.nudge_id, n.message, n.provider_used, n.created_at,
                       s.signal_type, s.severity
                FROM coach_nudges n
                LEFT JOIN spending_signals s ON s.signal_id = n.signal_id
                WHERE n.user_id = :u
                ORDER BY n.created_at DESC
                LIMIT :l
            """), {"u": user_id, "l": limit}).fetchall()
        return jsonify({"nudges": [{
            "nudge_id": str(r[0]), "message": r[1],
            "provider_used": display_label(config, r[2]),
            "created_at": r[3].isoformat() if r[3] else None,
            "signal_type": r[4], "severity": r[5],
        } for r in rows]})

    @app.route("/api/coach/nudges/<nudge_id>", methods=["GET"])
    def coach_get_nudge(nudge_id: str):
        from ..coach.tools import explain_nudge
        result = explain_nudge(user_id=session.get("user_id") or config.coach_default_user_id,
                               nudge_id=nudge_id, database_url=get_database_url())
        if not result:
            return jsonify({"error": "not found"}), 404
        result["provider_used"] = display_label(config, result.get("provider_used"))
        return jsonify(result)

    @app.route("/api/coach/chat", methods=["POST"])
    def coach_chat():
        from ..coach.agent import CoachAgent, default_llm_invoker
        from ..config.settings import get_config
        cfg = get_config()
        body = request.get_json(silent=True) or {}
        message = (body.get("message") or "").strip()
        if not message:
            return jsonify({"error": "message is required"}), 400
        # Never a user id from the body: /api/ enforces no sign-in, so that
        # would answer about anyone's spending.
        user_id = session.get("user_id") or cfg.coach_default_user_id
        context = ({"nudge_id": body["nudge_id"]}
                   if body.get("nudge_id") else None)

        agent = CoachAgent(
            database_url=get_database_url(),
            llm_invoker=default_llm_invoker,
            provider_name=cfg.ai_service,
            max_steps=cfg.coach_agent_max_steps,
        )
        try:
            reply = agent.converse(user_id=user_id, message=message,
                                   history=[], context=context)
        except ModelWarmingUp:
            raise
        except Exception as e:
            # A provider timeout or DB blip must come back as a retryable
            # coach message, not a raw 500 the UI renders as an error.
            print(f"coach chat failed: {e}")
            return jsonify({
                "message": "I could not reach the model just now. "
                           "Give it a moment and send that again.",
                "transient": True,
            }), 503
        reply["provider_used"] = display_label(config, reply.get("provider_used"))
        return jsonify(reply)

    @socketio.on("coach.join")
    def _coach_join(data=None):
        # The room comes from the session, never from the client, and is the
        # one every per-user event (nudges, agent activity, seeding) goes to.
        from flask_socketio import join_room

        from .assistant_api import user_room
        user_id = session.get("user_id")
        if user_id and verifier.on:
            # Socket.IO requests pass none of the page's request checks. Behind
            # IAP the handshake's own assertion says who is asking, as it does
            # for a page: yourself, or a persona you chose to view.
            who = verifier.identity(request.headers.get(iap.ASSERTION_HEADER))
            if who is None or user_id not in {staff.user_id_for(who.subject)} | _persona_ids():
                return
        if user_id:
            join_room(user_room(user_id))

    @app.route("/health/coach", methods=["GET"])
    def health_coach():

        from ..config.settings import get_config
        cfg = get_config()
        db_url = get_database_url()
        last_nudge_at = None
        db_ok = False
        if db_url:
            try:
                from ..db.engine import get_engine
                eng = get_engine(db_url)
                with eng.connect() as conn:
                    row = conn.execute(text(
                        "SELECT max(created_at) FROM coach_nudges"
                    )).fetchone()
                    last_nudge_at = (row[0].isoformat()
                                     if row and row[0] else None)
                    db_ok = True
            except Exception as e:
                coach_log.warning("health DB check failed: %s", e)

        components = {
            "db_reachable": db_ok,
            "webhook_secret_configured": bool(cfg.cdc_webhook_hmac_secret),
            "kafka_enabled": cfg.coach_kafka_enabled,
            "active_provider": _shown().provider,
            "actual": _actual().provider,
            "last_nudge_at": last_nudge_at,
        }
        overall = ("green" if db_ok and
                   components["webhook_secret_configured"]
                   else "degraded")
        return jsonify({"status": overall, "components": components}), 200

    # Error handlers
    def _wants_json() -> bool:
        return request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json"

    # Error pages never depend on the shell, so they render even when the
    # database (and with it the signed-in profile) is out of reach.
    @app.errorhandler(404)
    def not_found(error):
        if _wants_json():
            return jsonify({"error": "not_found"}), 404
        plain_page()
        return render_template("errors/error.html", code=404, brand_name=config.brand_name,
                               message="That page doesn't exist."), 404

    def _being_set_up_again() -> bool:
        """Whether the database really was emptied: its setup is running, or
        its schema is gone and the watch is about to start it. One missing
        table in a database that has its schema is an error like any other,
        and a page that says "getting ready" for ever would only hide it."""
        if app.extensions.get("banko_schema_watch") is None:
            return False
        if not all(readiness.is_ready(step) for step in ("schema", "personas")):
            return True
        try:
            from ..db.schema import schema_state
            return schema_state(config.database_url) == "missing"
        except Exception:
            return False

    @app.errorhandler(500)
    def server_error(error):
        # The request that finds the tables gone: the schema watch has been
        # poked and the setup is about to run again, so this one gets the
        # getting-ready answer the next ones will, not an error page.
        if missing_table(error) and _being_set_up_again():
            detail = "The database was rebuilt and is being set up again. Try again in a moment."
            if request.path.startswith("/api/"):
                return jsonify({"error": "warming_up", "detail": detail}), 503
            plain_page()
            return render_template("errors/warming.html", detail=detail, brand_name=config.brand_name), 503
        if _wants_json():
            return jsonify({"error": NEUTRAL_FAILED}), 500
        plain_page()
        return render_template("errors/error.html", code=500, brand_name=config.brand_name,
                               message=NEUTRAL_FAILED), 500

    # Register blueprints
    from .api_v1 import api_v1
    app.register_blueprint(api_v1)
    from .assistant_api import assistant_api
    app.register_blueprint(assistant_api)
    from .coach_api import coach_api
    app.register_blueprint(coach_api)
    from .agents_api import agents_api
    app.register_blueprint(agents_api)
    from .platform_api import platform_api
    app.register_blueprint(platform_api)
    # A load run's threads are daemons; stop it cleanly so its last
    # operations finish and the Stop event lands.
    import atexit

    from ..workers.traffic import stop_simulator
    atexit.register(stop_simulator)
    from .pages import pages
    app.register_blueprint(pages)

    # Shell context for all templates
    from .shell import shell_context, tab_icon_url
    app.context_processor(shell_context)
    # A global, not shell context: the getting-ready and error pages have no shell and link the icon too.
    app.jinja_env.globals["tab_icon_url"] = tab_icon_url

    def _checkpoint_tables_step() -> str:
        if not readiness.wait_for("schema", timeout=600):
            raise RuntimeError("the schema is not ready yet; the first question makes the checkpoint tables")
        from ..assistant import checkpoint
        checkpoint.ensure_tables()
        return "checkpoint tables present"

    def _set_up_database_again() -> None:
        """The database was emptied under this process (a cluster rebuilt
        from the chaos stage). Run the boot's database steps again: starting
        them marks the schema and the personas not ready, so pages show the
        getting-ready page meanwhile, as they do on a first boot."""
        from ..db.regions import clear_region_caches
        from ..services.caches import forget_merchants
        from ..services.seeding import forget_statuses
        from ..workers.traffic import stop_simulator
        try:
            stop_simulator()   # its customers went with the database
        except Exception:
            boot_log.warning("rebuild: the load simulator did not stop cleanly", exc_info=True)
        clear_region_caches()  # what was known about regions and row homes described the old database
        forget_statuses()
        forget_merchants()     # kept by data version, and the versions start over
        staff.forget()         # the accounts made for staff went with the database: the next visit makes them again
        coach = getattr(app, "_coach_handler", None)
        if coach is not None:
            coach.forget()     # the signals it gave up on, and the claims it held, were the old database's
        with persona_counts_lock:
            persona_counts.clear()
        from ..assistant import checkpoint
        checkpoint.tables_gone()   # before the gate reopens: a question in between makes them itself
        start_warmup(readiness, [
            ("schema", _schema_step),
            ("personas", _personas_step),
            ("locality", lambda: f"{len(run_pending_conversions(config.database_url))} conversions"),
        ], stop=warmup_stop, name="banko-rebuild-db")
        start_warmup(readiness, [("persona_data", _persona_data_step)], stop=warmup_stop, name="banko-rebuild-seed")
        start_warmup(readiness, [("assistant", _checkpoint_tables_step), ("checkpoint_ttl", _checkpoint_ttl_step)],
                     stop=warmup_stop, name="banko-rebuild-assistant")

    # Last, so every closure the steps call already exists.
    # Lane A needs no database. Lane B runs the gate (schema, personas)
    # first; locality conversions are online in CockroachDB, so they come
    # after the app is already usable.
    # The embedding model goes first: it needs nothing but the local disk,
    # while the provider check can wait on the network.
    start_warmup(readiness, [
        ("embedding_model", _model_step),
        ("ai_provider", _provider_step),
    ], stop=warmup_stop, name="banko-warmup-local")
    start_warmup(readiness, [
        ("schema", _schema_step),
        ("personas", _personas_step),
        ("demo_users", _expiry_step),
        ("coach", _coach_step),
        ("locality", lambda: f"{len(run_pending_conversions(config.database_url))} conversions"),
    ], stop=warmup_stop, name="banko-warmup-db")
    # Lane C: persona history. Background, so the ready line never waits
    # for it; progress shows on /api/health and the "seeding" socket event.
    readiness.mark_background("persona_data")
    readiness.mark_background("integrity")
    readiness.mark_background("rls")
    start_warmup(readiness, [("persona_data", _persona_data_step)], stop=warmup_stop, name="banko-warmup-seed")
    # Lane D: the assistant's checkpointer, then its tables' TTL, also background.
    readiness.mark_background("assistant")
    readiness.mark_background("checkpoint_ttl")
    start_warmup(readiness, [("assistant", _assistant_step), ("checkpoint_ttl", _checkpoint_ttl_step)],
                 stop=warmup_stop, name="banko-warmup-assistant")
    if config.iap_audience.strip() and config.iap_user_idle_days > 0 and not config.banko_skip_autosetup:
        threading.Thread(target=_expire_idle_daily, name="banko-idle-accounts", daemon=True).start()
    # A database emptied under this process is set up again (workers/schema_watch.py).
    # Not on --no-data runs and in tests, which make and drop tables themselves.
    if config.schema_watch_seconds > 0 and not config.banko_skip_autosetup:
        from ..db.engine import watch_missing_tables
        from ..db.schema import schema_state
        from ..workers.schema_watch import SchemaWatch
        watch = SchemaWatch(state=lambda: schema_state(config.database_url), gate_ready=_gate_ready,
                            rebuild=_set_up_database_again, interval=float(config.schema_watch_seconds),
                            stop=warmup_stop)
        app.extensions["banko_schema_watch"] = watch   # holds it: the engine only keeps a weak reference
        watch_missing_tables(watch)
        watch.start()
    return app
