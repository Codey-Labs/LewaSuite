---
description: "List every public table, method, and type in LewaHTTP."
---

# Reference

This page lists the public tables, methods, and types. Detailed pages are linked from [Getting started](getting-started.md).

## Top-level module

| Member | Signature | Meaning |
| --- | --- | --- |
| `Version` | `string` | Module version, `1.0.0` |
| `Enums` | `Enums` | Frozen symbol enum groups |
| `New` | `(config?: Config?) -> Session` | Creates a session. Bad config throws |
| `Basic` | `(user: string, password: string) -> Auth` | Basic auth. Bad setup throws |
| `Bearer` | `(token: string) -> Auth` | Bearer auth. Bad setup throws |
| `Jar` | `() -> Jar` | Creates an empty cookie jar |
| `Limiter` | `(perMinute: number, burst?: number) -> Limiter` | Creates a token bucket |
| `Mock` | `() -> Mock` | Creates a mock transport |
| `Get`, `Post`, `Put`, `Patch`, `Delete`, `Head`, `Options` | `(url: string, options?: Options?) -> Response` | One-shot calls on the shared default session |
| `Request` | `(method: Method, url: string, options?: Options?) -> Response` | One-shot request on the shared default session |
| `Parallel` | `(list: { ParallelItem }, options?: ParallelOptions?) -> { Response }` | One-shot parallel calls on the shared default session |
| `GetPromise`, `PostPromise`, `PutPromise`, `PatchPromise`, `DeletePromise`, `HeadPromise`, `OptionsPromise` | `(url: string, options?: Options?) -> Promise` | Promise forms on the shared default session |
| `RequestPromise` | `(method: Method, url: string, options?: Options?) -> Promise` | Promise request on the shared default session |

## Bundled modules

LewaHTTP contains two child ModuleScripts and requires them through relative `script` paths. It does not load anything from `ReplicatedStorage`.

| Child | Library | Exported types |
| --- | --- | --- |
| `LewaHTTP.Signal` | SignalPlus v3.7.2 | `Signal<Parameters...>`, `Connection` |
| `LewaHTTP.Promise` | Eryn's Promise v4 | `Promise` |

`LewaHTTP` re-exports these types as `LewaHTTP.Signal<T>`, `LewaHTTP.Connection`, and `LewaHTTP.Promise`. The `Promise` type is not generic. Every promise method returns `LewaHTTP.Promise`.

## Session

| Member | Signature | Meaning |
| --- | --- | --- |
| `OnRequest` | `Signal<RequestInfo>` | Fires before every try |
| `OnResponse` | `Signal<Response>` | Fires once when a call ends |
| `OnRetry` | `Signal<RetryInfo>` | Fires before each retry wait |
| `OnError` | `Signal<Response>` | Fires after `OnResponse` on failure |
| `Get`, `Post`, `Put`, `Patch`, `Delete`, `Head`, `Options` | `(url: string, options?: Options?) -> Response` | Request shortcuts |
| `Request` | `(method: Method, url: string, options?: Options?) -> Response` | Main request pipeline |
| `Parallel` | `(list: { ParallelItem }, options?: ParallelOptions?) -> { Response }` | Limited-concurrency requests |
| `GetPromise`, `PostPromise`, `PutPromise`, `PatchPromise`, `DeletePromise`, `HeadPromise`, `OptionsPromise` | `(url: string, options?: Options?) -> Promise` | Promise shortcuts |
| `RequestPromise` | `(method: Method, url: string, options?: Options?) -> Promise` | Promise request |
| `Stats` | `() -> Stats` | New frozen stats copy |
| `ClearCache` | `() -> ()` | Empties cache and bumps generation |

## Jar, Limiter, Mock

| Class | Methods |
| --- | --- |
| `Jar` | `Get(name)`, `Set(host, name, value)`, `Remove(name)`, `All()`, `Clear()`, `Count()` |
| `Limiter` | `Take()`, `TryTake()`, `Available()` |
| `Mock` | `Reply(method, urlPattern, reply)`, `Fail(method, urlPattern, errorCode?, errorText?)`, `Calls()`, `Clear()` |
| `Response` | `JSON()`, `Header(name)` |

## Types

```lua
export type EnumSymbol<Group> = { __enumGroup: Group }
export type Method = EnumSymbol<"Methods">
export type ErrorCode = EnumSymbol<"Errors">
export type RetryReason = EnumSymbol<"RetryReasons">
export type AuthKind = EnumSymbol<"AuthKinds">
export type Compression = EnumSymbol<"Compression">

export type HeaderValue = string | Secret
export type Headers = { [string]: HeaderValue }
export type ResponseHeaders = { [string]: string }

export type JSONValue =
	nil
	| boolean
	| number
	| string
	| { JSONValue }
	| { [string]: JSONValue }

export type QueryScalar = string | number | boolean
export type QueryValue = QueryScalar | { QueryScalar }
export type Query = { [string]: QueryValue }

export type FormValue = string | number | boolean
export type Form = { [string]: FormValue }

export type FileSpec = {
	Field: string,
	Name: string,
	ContentType: string?,
	Data: string,
}

export type Auth = {
	Kind: AuthKind,
	Value: string,
}

export type Options = {
	headers: Headers?,
	query: Query?,
	body: string?,
	json: JSONValue?,
	form: Form?,
	files: { FileSpec }?,
	timeout: number?,
	auth: Auth?,
	retries: number?,
	cache: number?,
	compress: Compression?,
	maxBytes: number?,
	retryUnsafe: boolean?,
}

export type Response = {
	OK: boolean,
	Status: number?,
	StatusText: string?,
	Headers: ResponseHeaders,
	Body: string,
	Data: JSONValue?,
	Error: ErrorCode?,
	ErrorText: string?,
	URL: string,
	Elapsed: number,
	Attempts: number,
	Size: number,
	FromCache: boolean,
	JSON: (self: Response) -> JSONValue?,
	Header: (self: Response, name: string) -> string?,
}

export type RequestInfo = {
	Method: Method,
	URL: string,
	Attempt: number,
}

export type RetryInfo = {
	Method: Method,
	URL: string,
	Attempt: number,
	Delay: number,
	Reason: RetryReason,
	Status: number?,
}

export type Stats = {
	Calls: number,
	Requests: number,
	Retries: number,
	CacheHits: number,
	Shared: number,
	BytesIn: number,
	BytesOut: number,
	Errors: number,
	LimitWaits: number,
	LimitWait: number,
}

export type ParallelItem = {
	method: Method,
	url: string,
	options: Options?,
}

export type ParallelOptions = {
	limit: number?,
}

export type Cookie = {
	Name: string,
	Value: string,
	Domain: string,
	HostOnly: boolean,
	Path: string,
	Secure: boolean,
	HttpOnly: boolean,
	ExpiresAt: number?,
}

export type MockRequest = {
	Method: Method,
	URL: string,
	Headers: Headers,
	Body: string,
	Timeout: number?,
	Compress: Compression,
}

export type MockReply = {
	Status: number?,
	StatusText: string?,
	Headers: { [string]: string }?,
	Body: string?,
	Delay: number?,
	Error: ErrorCode?,
	ErrorText: string?,
}

export type MockCall = MockRequest

export type Config = {
	base: string?,
	headers: Headers?,
	auth: Auth?,
	timeout: number?,
	retries: number?,
	retryWait: number?,
	limiter: Limiter?,
	cache: number?,
	maxBytes: number?,
	compress: Compression?,
	cookies: Jar?,
	mock: Mock?,
}
```

## Enum groups

`Enums.Methods`: `Get`, `Post`, `Put`, `Patch`, `Delete`, `Head`, `Options`.

`Enums.Errors`: `HttpStatus`, `Timeout`, `Network`, `HttpDisabled`, `RateLimited`, `TooLarge`, `BadURL`, `BadHeader`, `BadBody`, `BadOptions`.

`Enums.RetryReasons`: `Timeout`, `Network`, `RateLimited`, `RequestTimeout`, `ServerError`.

`Enums.AuthKinds`: `Basic`, `Bearer`.

`Enums.Compression`: `None`, `Gzip`.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local api = LewaHTTP.New({ base = "https://api.example.com", cache = 30 })
local res = api:Get("/users/1")
print(res.OK, res:Header("content-type"), res:JSON())
print(api:Stats().Requests, api:Stats().CacheHits)
api:ClearCache()
print(tostring(E.Errors.HttpStatus))
```
