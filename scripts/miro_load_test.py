"""Measure MIRO API load through a local SSH tunnel (Python 3, standard library)."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from http.client import HTTPException
import json
import math
from pathlib import Path
from threading import Event, Lock
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request(port, path, method="GET", body=None, content_type=None):
    started = monotonic()
    headers = {"Accept": "application/json"}
    if content_type:
        headers["Content-Type"] = content_type
    req = Request(f"http://127.0.0.1:{port}{path}", body, headers, method=method)
    opener = build_opener(ProxyHandler({}), NoRedirect())
    try:
        with opener.open(req, timeout=10) as response:
            code, data = response.status, response.read(1024 * 1024)
    except HTTPError as error:
        with error:
            code, data = error.code, error.read(4096)
    except (URLError, OSError, HTTPException) as error:
        return 0, {"error": str(error)}, monotonic() - started
    try:
        payload = json.loads(data)
    except (ValueError, UnicodeError):
        payload = None
    return code, payload, monotonic() - started


def multipart(fields, image):
    boundary = uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
        for key, value in fields.items()
    ]
    parts.extend([
        f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="test.jpg"\r\n'
        'Content-Type: image/jpeg\r\n\r\n'.encode(),
        image,
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def message(payload, fallback):
    if isinstance(payload, dict):
        return str(payload.get("errorMessage") or payload.get("error") or fallback)[:200]
    return fallback


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[math.ceil(len(ordered) * fraction) - 1], 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["browse", "jobs"])
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--users", type=int, choices=range(1, 101), metavar="1..100", default=1)
    parser.add_argument("--timeout", type=int, default=900, help="Job wait limit in seconds")
    parser.add_argument("--max-p95", type=float, help="Optional passing p95 limit, in seconds")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--style-id")
    parser.add_argument("--color-id")
    parser.add_argument("--length", choices=["short", "medium", "long"], default="short")
    parser.add_argument("--style", default="layered")
    parser.add_argument("--color", default="#1A1A1A")
    parser.add_argument("--submit", action="store_true", help="Allow real jobs to be created")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.timeout <= 0:
        parser.error("Specify a valid port and positive timeout.")

    if args.mode == "jobs":
        if not (args.submit and args.image and args.style_id and args.color_id):
            parser.error("jobs requires --submit, --image, --style-id and --color-id.")
        if not args.image.is_file() or args.image.stat().st_size > 6_000_000:
            parser.error("Specify an existing JPEG file no larger than 6 MB.")
        image = args.image.read_bytes()
        if not image.startswith(b"\xff\xd8\xff"):
            parser.error("The input must be a JPEG.")
        body, content_type = multipart({
            "styleId": args.style_id, "colorId": args.color_id,
            "length": args.length, "style": args.style, "color": args.color,
        }, image)

    status, health, _ = request(args.port, "/api/health")
    if status != 200 or not isinstance(health, dict) or health.get("backend") != "ok":
        parser.exit(2, f"MIRO health check failed (HTTP {status}): {message(health, 'check SSH tunnel')}\n")
    if args.mode == "jobs" and health.get("ml") != "ok":
        parser.exit(2, "ML health check failed. No jobs were submitted.\n")

    counts = Counter()
    errors = Counter()
    timings = {"browse": [], "submit": [], "complete": []}
    active_jobs = {}
    queue_peaks = {"position": None, "eta_seconds": None}
    lock = Lock()
    start = Event()

    def record(label, code=None, seconds=None, error=None, finished=None):
        with lock:
            counts[label] += 1
            if finished is not None:
                active_jobs.pop(finished, None)
            if code is not None:
                counts[f"{label}_http_{code or 'connection_error'}"] += 1
            if seconds is not None:
                timings[label].append(seconds)
            if error:
                errors[error] += 1

    def observe_job(index, data, default_status=None):
        status = data.get("status", default_status)
        position = data.get("position")
        eta = data.get("etaSeconds")
        position = position if status == "queued" and type(position) is int and position >= 0 else None
        eta = eta if status == "queued" and type(eta) is int and eta >= 0 else None
        with lock:
            active_jobs[index] = (status, position, eta)
            for key, value in (("position", position), ("eta_seconds", eta)):
                if value is not None:
                    queue_peaks[key] = max(value, queue_peaks[key] or 0)

    def queue_snapshot():
        with lock:
            queued = [(position, eta) for status, position, eta in active_jobs.values() if status == "queued"]
            return {
                "accepted": counts["accepted"],
                "queued": len(queued),
                "processing": sum(status == "processing" for status, _, _ in active_jobs.values()),
                "complete": counts["complete"],
                "failed": counts["failed"],
                "rejected": counts["rejected"],
                "unconfirmed": counts["timed_out"] + counts["poll_failed"],
                "current_max_position": max((position for position, _ in queued if position is not None), default=None),
                "current_max_eta_seconds": max((eta for _, eta in queued if eta is not None), default=None),
                "peak_position": queue_peaks["position"],
                "peak_eta_seconds": queue_peaks["eta_seconds"],
            }

    def print_progress(elapsed):
        info = queue_snapshot()
        position = info["current_max_position"]
        eta = info["current_max_eta_seconds"]
        print(
            f"[{elapsed:.0f}s] 접수 {info['accepted']}/{args.users} | "
            f"대기 {info['queued']} | 처리 {info['processing']} | 완료 {info['complete']} | "
            f"실패 {info['failed']} | 접수 실패 {info['rejected']} | 미확인 {info['unconfirmed']} | "
            f"최대 순번 {position if position is not None else '-'} | "
            f"예상 대기 {str(eta) + '초' if eta is not None else '-'}",
            flush=True,
        )

    def user(index):
        start.wait()
        began = monotonic()
        if args.mode == "browse":
            ok = True
            for path in ("/api/styles", "/api/colors"):
                code, data, _ = request(args.port, path)
                record("catalog", code)
                if code != 200 or not isinstance(data, (dict, list)):
                    ok = False
                    record("catalog_error", error=f"{path}: {message(data, f'HTTP {code}')}")
            if ok:
                record("browse", seconds=monotonic() - began)
            return

        code, data, elapsed = request(args.port, "/api/jobs", "POST", body, content_type)
        record("submit", code, elapsed)
        if code != 202 or not isinstance(data, dict) or not isinstance(data.get("jobId"), str) or not data["jobId"]:
            record("rejected", error=f"submit HTTP {code}: {message(data, 'no jobId')}")
            return
        record("accepted")
        observe_job(index, data, default_status="queued")
        path = "/api/jobs/" + quote(data["jobId"], safe="")
        deadline = began + args.timeout
        # Offset polling so the status endpoint does not receive a synchronized burst.
        sleep(min(1 + (index % 20) * 0.15, max(0, deadline - monotonic())))
        while monotonic() < deadline:
            code, data, _ = request(args.port, path)
            record("poll", code)
            if code in (401, 403, 404):
                record("poll_failed", error=f"poll HTTP {code}: {message(data, 'job unavailable')}", finished=index)
                return
            if code == 200:
                state = data.get("status") if isinstance(data, dict) else None
                if state == "done":
                    record("complete", seconds=monotonic() - began, finished=index)
                    return
                if state == "failed":
                    record("failed", error=message(data, "job failed"), finished=index)
                    return
                if state not in ("queued", "processing"):
                    record("poll_failed", error=f"unexpected status: {state}", finished=index)
                    return
                observe_job(index, data)
            sleep(min(3, max(0, deadline - monotonic())))
        record("timed_out", error="job did not finish before the wait limit", finished=index)

    with ThreadPoolExecutor(max_workers=args.users) as executor:
        futures = [executor.submit(user, index) for index in range(args.users)]
        began = monotonic()
        print(f"Starting {args.mode}: {args.users} users", flush=True)
        start.set()
        if args.mode == "jobs":
            pending = futures
            while pending:
                _, pending = wait(pending, timeout=2)
                print_progress(monotonic() - began)
        for future in futures:
            future.result()

    metric = "browse" if args.mode == "browse" else "complete"
    p95 = percentile(timings[metric], 0.95)
    passed = counts[metric] == args.users and (
        args.max_p95 is None or (p95 is not None and p95 <= args.max_p95)
    )
    print(json.dumps({
        "mode": args.mode,
        "users": args.users,
        "passed": passed,
        "p95_limit_seconds": args.max_p95,
        "total_seconds": round(monotonic() - began, 3),
        "counts": dict(counts),
        **({"queue": queue_snapshot()} if args.mode == "jobs" else {}),
        "p95_seconds": {name: percentile(values, 0.95) for name, values in timings.items()},
        "errors": dict(errors),
    }, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
