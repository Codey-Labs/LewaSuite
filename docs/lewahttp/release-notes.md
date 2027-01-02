---
description: "See what LewaHTTP v1.0.0 includes, its limits, and its test coverage."
---

# Release notes

## v1.0.0

The first release of LewaHTTP: a Python Requests style HTTP client for Roblox Luau over `HttpService:RequestAsync`.

### Features

- Sessions built from one config table with `LewaHTTP.New`. Bad config throws.
- One-shot helpers and synchronous session methods for GET, POST, PUT, PATCH, DELETE, HEAD, OPTIONS, and `Request`.
- Bundled `Signal` (SignalPlus) and `Promise` (Eryn's Promise v4) child ModuleScripts. Every require uses a relative `script` path. Nothing is loaded from `ReplicatedStorage`.
- Promise forms of every request method using the bundled `LewaHTTP.Promise` module and its exported `Promise` type.
- `Parallel` requests with bounded concurrency and stable result order.
- Cookie jars that capture `Set-Cookie` from every reply, match domain and path, and send cookies on later calls.
- Basic and Bearer auth helpers.
- GET cache with TTL, ETag revalidation, in-flight sharing, `Cache-Control` handling, and `ClearCache`.
- Retries with exponential backoff, jitter, `Retry-After`, safe method defaults, and `retryUnsafe`.
- Token bucket rate limiter that can be shared across sessions.
- `OnRequest`, `OnResponse`, `OnRetry`, and `OnError` signals using the bundled `LewaHTTP.Signal` module.
- Scriptable `Mock` transport for deterministic tests.
- Stats counters and JSON / case-insensitive header helpers on responses.
- Frozen symbol enums under `LewaHTTP.Enums` for methods, errors, retry reasons, auth kinds, and compression.
- Strict Luau types in every source file with `--!strict` and `--!optimize 2`. No `any` or `unknown` annotations.

### Limits and notes

- Roblox limits external requests to 500 per minute per server. The limiter tracks only calls made through the limiter you pass to sessions.
- Requests run on the server. Clients cannot use `HttpService` for external calls.
- Roblox follows redirects itself, and response bodies are capped near 1 MB. `maxBytes` sets a lower limit.
- `timeout` is per try, in whole seconds, 1 to 30. Total time can be longer because of retries, waits, and the limiter.
- Cancelling a promise does not stop an HTTP call that was already sent; signals, cache updates, and shared waiters continue.
- The bundled Promise module provides promise chaining and the `Promise` type. LewaHTTP adds no promise library, wrapper, or type of its own.
- Repeated `Set-Cookie` headers may be joined by Roblox. The cookie splitter handles the common case and drops what it cannot parse.
- `SameSite` and JSON null round-trips are not supported in v1.
- Streaming, Server-Sent Events, WebSockets, and `ParallelPromise` are out of scope for v1.

### Testing

Lune tests run with shims for the Roblox services (`HttpService`, `task`, `typeof`, `Enum`). The `task` shim contains errors from spawned threads like Roblox, and the harness sets the bundled Promise module's `TEST` flag to mute intentional unhandled-rejection warnings. Signal and Promise run from the bundled source files:

```bash
cd LewaHTTP
for f in tests/test_*.luau; do
	case "$f" in
		*test_all_studio*) continue ;;
	esac
	lune run "$f" || exit 1
done
stylua --check src tests
lune run tests/test_perf.luau
```

The last local Lune run exited 0 and passed 1,161 checks across 13 test files; the loop also runs `test_perf.luau`.

For Studio, insert `src` at `ReplicatedStorage.LewaHTTP` and `tests/test_all_studio.luau` as `ReplicatedStorage.LewaHTTPStudioTest`. Run:

```lua
return require(game:GetService("ReplicatedStorage").LewaHTTPStudioTest)()
```

The Studio test returns three values: `checks`, `failed`, and a list of failure labels. It loads the bundled `LewaHTTP.Signal` and `LewaHTTP.Promise` children and finds `LewaHTTP` through `script.Parent`.

Verified in **More Lewa** (place `76670432630126`) on Studio `0.751.0.7511608`:

- 309 checks, 309 passed, 0 failed.
- Bundled Signal and Promise children load through relative `script` requires; `Support/Async` is gone.
- Session table read-only, cache, retries, limiter, cookies, auth, `Parallel`, signals, promise chaining/cancellation, and top-level helpers.
- `Clock.Now()` advances during `task.wait`.
- Live HTTPS check: `HttpService.HttpEnabled` was true and a GET to `https://example.com/` returned status 200 with a 577-byte body.

### Benchmarks

Recorded with `tests/test_perf.luau` on `Lune 0.10.5`, `macos aarch64` (macOS 26.3, Darwin 25.3.0), run with `--!optimize 2`:

| Benchmark | Time per operation |
| --- | --- |
| URL join without query | 3.719 us |
| URL join with six-key query | 17.755 us |
| Header merge, 5 defaults plus 2 overrides | 0.279 us |
| Cache key for 5 headers | 1.640 us |
| Basic auth encode, 32-byte password | 11.814 us |
| Set-Cookie parse with 5 attributes | 9.010 us |
| Retry delay math | 0.482 us |
| Limiter `TryTake` | 0.152 us |
| Response copy | 1.206 us |
| Mock session GET, cache off (10k) | 11.646 us |
| Mock session GET, cache on (10k) | 7.070 us |

Cache on was 1.65x faster than cache off for the 10,000-call mock loop. These numbers are from one machine and Lune run; measure on your own setup before making performance claims.
