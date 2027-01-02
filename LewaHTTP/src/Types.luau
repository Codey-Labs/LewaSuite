--!strict
--!optimize 2
-- Shared public types for LewaHTTP. This module has no runtime dependencies.

export type EnumSymbol<Group> = { __enumGroup: Group }
export type Method = EnumSymbol<"Methods">
export type ErrorCode = EnumSymbol<"Errors">
export type RetryReason = EnumSymbol<"RetryReasons">
export type AuthKind = EnumSymbol<"AuthKinds">
export type Compression = EnumSymbol<"Compression">

export type HeaderValue = string | Secret
export type Headers = { [string]: HeaderValue }
export type ResponseHeaders = { [string]: string }

export type JSONValue = nil | boolean | number | string | { JSONValue } | { [string]: JSONValue }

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

return table.freeze({})
