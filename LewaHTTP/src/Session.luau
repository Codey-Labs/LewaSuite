--!strict
--!optimize 2
-- Session request pipeline, cache, retry, signals, stats, and promises.
--
-- Behaviour rules:
-- - Bad config throws at New. Bad call input returns a failed Response.
-- - Promise methods reject with the failed Response.
-- - HttpStatus keeps Status and Body. Transport failures have Status = nil.
-- - TooLarge keeps Status and Headers, drops Body, keeps Size.
-- - Retries: Timeout, Network, RateLimited; HTTP 408, 429, 500, 502, 503, 504.
-- - Safe methods retry by default; POST and PATCH need retryUnsafe.
-- - GET cache only. Key = URL + sorted effective headers. Secrets skip cache.
-- - ClearCache bumps generation; old in-flight calls do not store.
-- - Cookies capture from every reply, never from cache hits.
-- - Cancelling a promise does not cancel an HTTP call already sent.

local Clock = require(script.Parent.Support.Clock)
local PromiseModule = require(script.Parent.Promise)
local SignalModule = require(script.Parent.Signal)
local Scheduler = require(script.Parent.Support.Scheduler)
local Enums = require(script.Parent.Enums)
local Types = require(script.Parent.Types)
local ConfigModule = require(script.Parent.Config)
local Auth = require(script.Parent.Auth)
local Jar = require(script.Parent.Jar)
local Limiter = require(script.Parent.Limiter)
local Mock = require(script.Parent.Mock)
local Cache = require(script.Parent.Internal.Cache)
local EnumSets = require(script.Parent.Internal.EnumSets)
local Headers = require(script.Parent.Internal.Headers)
local JSON = require(script.Parent.Internal.JSON)
local Response = require(script.Parent.Internal.Response)
local Retry = require(script.Parent.Internal.Retry)
local Transport = require(script.Parent.Internal.Transport)
local URL = require(script.Parent.Internal.URL)

--[=[
	A LewaHTTP session with one config table. Create it with `LewaHTTP.New`.
	One session owns its cache, stats, default headers, auth, and cookie jar.

	@class Session
	@__index PublicMethods
]=]

--[=[
	Fires before every try, after any limiter wait.
	@prop OnRequest Signal<RequestInfo>
	@within Session
	@readonly
]=]

--[=[
	Fires once when a call ends, with a copy of the Response.
	@prop OnResponse Signal<Response>
	@within Session
	@readonly
]=]

--[=[
	Fires before the wait for each retry.
	@prop OnRetry Signal<RetryInfo>
	@within Session
	@readonly
]=]

--[=[
	Fires after OnResponse when a call fails.
	@prop OnError Signal<Response>
	@within Session
	@readonly
]=]

local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

type Public = {
	OnRequest: SignalModule.Signal<Types.RequestInfo>,
	OnResponse: SignalModule.Signal<Types.Response>,
	OnRetry: SignalModule.Signal<Types.RetryInfo>,
	OnError: SignalModule.Signal<Types.Response>,
}

type Private = {
	base: string?,
	headers: { Headers.Entry },
	auth: Types.Auth?,
	timeout: number?,
	retries: number,
	retryWait: number,
	limiter: Limiter.Limiter?,
	cacheTime: number,
	maxBytes: number?,
	compress: Types.Compression,
	jar: Jar.Jar,
	mock: Mock.Mock?,
	store: Cache.Store,
	stats: Types.Stats,
}

export type Session = typeof(setmetatable({} :: Public, PublicAPI))
type SessionPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

local Private = setmetatable({} :: { [Session]: SessionPrivate }, { __mode = "k" })
local Exposed = {}

local OPTION_KEYS: { [string]: boolean } = table.freeze({
	headers = true,
	query = true,
	body = true,
	json = true,
	form = true,
	files = true,
	timeout = true,
	auth = true,
	retries = true,
	cache = true,
	compress = true,
	maxBytes = true,
	retryUnsafe = true,
})

local PARALLEL_ITEM_KEYS: { [string]: boolean } = table.freeze({
	method = true,
	url = true,
	options = true,
})

local FILE_KEYS: { [string]: boolean } = table.freeze({
	Field = true,
	Name = true,
	ContentType = true,
	Data = true,
})

local function isFinite(value: number): boolean
	return value == value and value ~= math.huge and value ~= -math.huge
end

local function hasCRLF(text: string): boolean
	return string.find(text, "[\r\n]") ~= nil
end

local function escapeQuoted(text: string): string
	local escaped = string.gsub(text, "\\", "\\\\")
	return (string.gsub(escaped, '"', '\\"'))
end

local function buildMultipart(boundary: string, files: { Types.FileSpec }): string
	local parts: { string } = {}
	local count = 0
	for i = 1, #files do
		local file = files[i]
		count += 1
		parts[count] = "--" .. boundary
		count += 1
		parts[count] = 'Content-Disposition: form-data; name="'
			.. escapeQuoted(file.Field)
			.. '"; filename="'
			.. escapeQuoted(file.Name)
			.. '"'
		if file.ContentType ~= nil then
			count += 1
			parts[count] = "Content-Type: " .. file.ContentType
		end
		count += 1
		parts[count] = ""
		count += 1
		parts[count] = file.Data
	end
	count += 1
	parts[count] = "--" .. boundary .. "--"
	return table.concat(parts, "\r\n")
end

local function copyResponseHeaders(headers: Types.ResponseHeaders): Types.ResponseHeaders
	local copy: Types.ResponseHeaders = {}
	for key, value in pairs(headers) do
		if type(key) == "string" and type(value) == "string" then
			copy[key] = value
		end
	end
	return copy
end

function PrivateMethods.BadResponse(
	self: SessionPrivate,
	pub: Session,
	code: Types.ErrorCode,
	text: string,
	url: string,
	t0: number
): Types.Response
	local res = Response.Failure(url, code, text, 0, Clock.Now() - t0)
	self.stats.Errors += 1
	pub.OnResponse:Fire(Response.Copy(res, res.Elapsed, false, 0))
	pub.OnError:Fire(Response.Copy(res, res.Elapsed, false, 0))
	return res
end

--[=[
	Sends a request with any method. Bad call input returns a failed Response
	with Attempts = 0; it never throws.

	@within Session
	@param method Method
	@param url string
	@param options Options?
	@return Response
]=]
function PublicMethods.Request(
	self: Session,
	method: Types.Method,
	url: string,
	options: Types.Options?
): Types.Response
	local private = Private[self]
	local t0 = Clock.Now()
	private.stats.Calls += 1
	local urlText = if type(url) == "string" then url else ""

	if not EnumSets.IsMethod(method) then
		return private:BadResponse(
			self,
			Enums.Errors.BadOptions,
			"method must be a LewaHTTP.Methods enum.",
			urlText,
			t0
		)
	end
	if type(url) ~= "string" then
		return private:BadResponse(self, Enums.Errors.BadURL, "url must be a string.", "", t0)
	end
	local joined = URL.Join(private.base, url)
	if not joined.OK then
		return private:BadResponse(
			self,
			Enums.Errors.BadURL,
			joined.Error or "URL must be https and valid.",
			urlText,
			t0
		)
	end
	local finalURL = joined.URL
	if options ~= nil and type(options) ~= "table" then
		return private:BadResponse(self, Enums.Errors.BadOptions, "options must be a table.", finalURL, t0)
	end
	if options ~= nil and options.query ~= nil then
		if type(options.query) ~= "table" then
			return private:BadResponse(self, Enums.Errors.BadOptions, "query must be a table.", finalURL, t0)
		end
		local queryOk, encodedQuery = URL.BuildQuery(options.query)
		if not queryOk then
			return private:BadResponse(self, Enums.Errors.BadOptions, encodedQuery, finalURL, t0)
		end
		finalURL = URL.AppendQuery(finalURL, encodedQuery)
	end

	local optHeaders: Types.Headers? = nil
	local optBody: string? = nil
	local hasJson = false
	local jsonValue: Types.JSONValue = nil
	local optForm: Types.Form? = nil
	local optFiles: { Types.FileSpec }? = nil
	local optTimeout: number? = nil
	local optAuth: Types.Auth? = nil
	local optRetries: number? = nil
	local optCache: number? = nil
	local optCompress: Types.Compression? = nil
	local optMaxBytes: number? = nil
	local optRetryUnsafe = false

	if options ~= nil then
		for key in pairs(options) do
			if type(key) ~= "string" or OPTION_KEYS[key] ~= true then
				return private:BadResponse(
					self,
					Enums.Errors.BadOptions,
					"unknown option field " .. tostring(key) .. ".",
					finalURL,
					t0
				)
			end
		end
		local bodyCount = 0
		if options.body ~= nil then
			bodyCount += 1
		end
		if options.json ~= nil then
			bodyCount += 1
		end
		if options.form ~= nil then
			bodyCount += 1
		end
		if options.files ~= nil then
			bodyCount += 1
		end
		if bodyCount > 1 then
			return private:BadResponse(
				self,
				Enums.Errors.BadBody,
				"Use only one of body, json, form, or files.",
				finalURL,
				t0
			)
		end
		if bodyCount == 1 and (method == Enums.Methods.Get or method == Enums.Methods.Head) then
			return private:BadResponse(
				self,
				Enums.Errors.BadBody,
				"GET and HEAD requests cannot have a body.",
				finalURL,
				t0
			)
		end

		optHeaders = options.headers
		if options.body ~= nil then
			local rawBody = options.body
			if type(rawBody) ~= "string" then
				return private:BadResponse(self, Enums.Errors.BadOptions, "body must be a string.", finalURL, t0)
			end
			optBody = rawBody
		end
		if options.json ~= nil then
			hasJson = true
			jsonValue = options.json
		end
		if options.form ~= nil then
			local rawForm = options.form
			if type(rawForm) ~= "table" then
				return private:BadResponse(self, Enums.Errors.BadOptions, "form must be a table.", finalURL, t0)
			end
			optForm = rawForm
		end
		if options.files ~= nil then
			local rawFiles = options.files
			if type(rawFiles) ~= "table" then
				return private:BadResponse(self, Enums.Errors.BadOptions, "files must be a list.", finalURL, t0)
			end
			local fileCount = 0
			for key in pairs(rawFiles) do
				if type(key) ~= "number" or key < 1 or key % 1 ~= 0 then
					return private:BadResponse(self, Enums.Errors.BadBody, "files must be a dense list.", finalURL, t0)
				end
				fileCount += 1
			end
			if fileCount ~= #rawFiles then
				return private:BadResponse(self, Enums.Errors.BadBody, "files must be a dense list.", finalURL, t0)
			end
			for i = 1, #rawFiles do
				local file = rawFiles[i]
				if type(file) ~= "table" then
					return private:BadResponse(
						self,
						Enums.Errors.BadBody,
						"each files item must be a table.",
						finalURL,
						t0
					)
				end
				for key in pairs(file) do
					if type(key) ~= "string" or FILE_KEYS[key] ~= true then
						return private:BadResponse(
							self,
							Enums.Errors.BadBody,
							"unknown file field " .. tostring(key) .. ".",
							finalURL,
							t0
						)
					end
				end
				local field = file.Field
				local name = file.Name
				local contentType = file.ContentType
				local data = file.Data
				if type(field) ~= "string" or field == "" then
					return private:BadResponse(
						self,
						Enums.Errors.BadBody,
						"file Field must be a non-empty string.",
						finalURL,
						t0
					)
				end
				if type(name) ~= "string" or name == "" then
					return private:BadResponse(
						self,
						Enums.Errors.BadBody,
						"file Name must be a non-empty string.",
						finalURL,
						t0
					)
				end
				if type(data) ~= "string" then
					return private:BadResponse(self, Enums.Errors.BadBody, "file Data must be a string.", finalURL, t0)
				end
				if contentType ~= nil and type(contentType) ~= "string" then
					return private:BadResponse(
						self,
						Enums.Errors.BadBody,
						"file ContentType must be a string.",
						finalURL,
						t0
					)
				end
				if hasCRLF(field) or hasCRLF(name) or (contentType ~= nil and hasCRLF(contentType)) then
					return private:BadResponse(
						self,
						Enums.Errors.BadBody,
						"file fields cannot contain CR or LF.",
						finalURL,
						t0
					)
				end
			end
			optFiles = rawFiles
		end
		if options.timeout ~= nil then
			local rawTimeout = options.timeout
			if
				type(rawTimeout) ~= "number"
				or not isFinite(rawTimeout)
				or rawTimeout % 1 ~= 0
				or rawTimeout < 1
				or rawTimeout > 30
			then
				return private:BadResponse(
					self,
					Enums.Errors.BadOptions,
					"timeout must be a whole number from 1 to 30.",
					finalURL,
					t0
				)
			end
			optTimeout = rawTimeout
		end
		if options.auth ~= nil then
			if not Auth.IsAuth(options.auth) then
				return private:BadResponse(
					self,
					Enums.Errors.BadOptions,
					"auth must be from LewaHTTP.Basic or LewaHTTP.Bearer.",
					finalURL,
					t0
				)
			end
			optAuth = options.auth
		end
		if options.retries ~= nil then
			local rawRetries = options.retries
			if
				type(rawRetries) ~= "number"
				or not isFinite(rawRetries)
				or rawRetries % 1 ~= 0
				or rawRetries < 0
				or rawRetries > 10
			then
				return private:BadResponse(
					self,
					Enums.Errors.BadOptions,
					"retries must be a whole number from 0 to 10.",
					finalURL,
					t0
				)
			end
			optRetries = rawRetries
		end
		if options.cache ~= nil then
			local rawCache = options.cache
			if type(rawCache) ~= "number" or not isFinite(rawCache) or rawCache < 0 then
				return private:BadResponse(
					self,
					Enums.Errors.BadOptions,
					"cache must be a finite number 0 or more.",
					finalURL,
					t0
				)
			end
			optCache = rawCache
		end
		if options.compress ~= nil then
			if not EnumSets.IsCompression(options.compress) then
				return private:BadResponse(
					self,
					Enums.Errors.BadOptions,
					"compress must be a LewaHTTP.Compression enum.",
					finalURL,
					t0
				)
			end
			optCompress = options.compress
		end
		if options.maxBytes ~= nil then
			local rawMaxBytes = options.maxBytes
			if
				type(rawMaxBytes) ~= "number"
				or not isFinite(rawMaxBytes)
				or rawMaxBytes % 1 ~= 0
				or rawMaxBytes < 0
			then
				return private:BadResponse(
					self,
					Enums.Errors.BadOptions,
					"maxBytes must be a whole number 0 or more.",
					finalURL,
					t0
				)
			end
			optMaxBytes = rawMaxBytes
		end
		if options.retryUnsafe ~= nil then
			local rawRetryUnsafe = options.retryUnsafe
			if type(rawRetryUnsafe) ~= "boolean" then
				return private:BadResponse(
					self,
					Enums.Errors.BadOptions,
					"retryUnsafe must be a boolean.",
					finalURL,
					t0
				)
			end
			optRetryUnsafe = rawRetryUnsafe
		end
	end

	local entries = Headers.Merge(private.headers, {})
	local callAuthHeader: Headers.Entry? = nil
	if optHeaders ~= nil then
		local normalized = Headers.Normalize(optHeaders)
		if not normalized.OK then
			return private:BadResponse(
				self,
				Enums.Errors.BadHeader,
				normalized.Error or "Invalid headers.",
				finalURL,
				t0
			)
		end
		entries = Headers.Merge(entries, normalized.Entries)
		for i = 1, #normalized.Entries do
			if normalized.Entries[i].Lower == "authorization" then
				callAuthHeader = normalized.Entries[i]
				break
			end
		end
	end
	if optAuth ~= nil then
		Headers.Set(entries, "Authorization", optAuth.Value)
	elseif callAuthHeader ~= nil then
		-- Per-call Authorization header wins over session auth.
	elseif private.auth ~= nil then
		Headers.Set(entries, "Authorization", private.auth.Value)
	end
	if not Headers.Has(entries, "cookie") then
		local cookieHeader = private.jar:HeaderFor(finalURL, Clock.Epoch())
		if cookieHeader ~= nil then
			Headers.Set(entries, "Cookie", cookieHeader)
		end
	end
	local boundary: string? = nil
	if hasJson then
		if not Headers.Has(entries, "content-type") then
			Headers.Set(entries, "Content-Type", "application/json")
		end
	elseif optForm ~= nil then
		if not Headers.Has(entries, "content-type") then
			Headers.Set(entries, "Content-Type", "application/x-www-form-urlencoded")
		end
	elseif optFiles ~= nil then
		boundary = "LewaHTTP-" .. JSON.GuidCompact()
		Headers.Set(entries, "Content-Type", "multipart/form-data; boundary=" .. boundary)
	end

	local body = ""
	if optBody ~= nil then
		body = optBody
	elseif hasJson then
		local encodeOk, encoded = JSON.Encode(jsonValue)
		if not encodeOk then
			return private:BadResponse(self, Enums.Errors.BadBody, "JSON encode failed: " .. encoded, finalURL, t0)
		end
		body = encoded
	elseif optForm ~= nil then
		local formOk, encoded = URL.BuildForm(optForm)
		if not formOk then
			return private:BadResponse(self, Enums.Errors.BadBody, encoded, finalURL, t0)
		end
		body = encoded
	elseif optFiles ~= nil then
		body = buildMultipart(boundary or "", optFiles)
	end

	local timeout: number? = if optTimeout ~= nil then optTimeout else private.timeout
	local retries: number = if optRetries ~= nil then optRetries else private.retries
	local cacheTime: number = if optCache ~= nil then optCache else private.cacheTime
	local maxBytes: number? = if optMaxBytes ~= nil then optMaxBytes else private.maxBytes
	local compress: Types.Compression = if optCompress ~= nil then optCompress else private.compress
	local retryUnsafe = optRetryUnsafe

	local pendingKey: string? = nil
	local pendingRef: Cache.Pending? = nil
	local revalidateEntry: Cache.Entry? = nil
	local cacheable = method == Enums.Methods.Get and cacheTime > 0 and not Headers.HasNoStore(entries)
	if cacheable then
		local keyOk, headerKey = Headers.CacheKey(entries)
		if keyOk then
			local key = "GET\n" .. finalURL .. "\n" .. headerKey
			local existingPending = Cache.FindPending(private.store, key)
			if existingPending ~= nil then
				local raw = Cache.WaitForPending(existingPending)
				local shared = Response.Copy(raw, Clock.Now() - t0, true, 0)
				if maxBytes ~= nil and shared.OK and #shared.Body > maxBytes then
					shared = Response.TooLarge(
						finalURL,
						shared.Status :: number,
						shared.StatusText or "",
						shared.Headers,
						#shared.Body,
						maxBytes,
						0,
						shared.Elapsed
					)
					shared.FromCache = true
				end
				private.stats.Shared += 1
				if not shared.OK then
					private.stats.Errors += 1
				end
				self.OnResponse:Fire(Response.Copy(shared, shared.Elapsed, true, 0))
				if not shared.OK then
					self.OnError:Fire(Response.Copy(shared, shared.Elapsed, true, 0))
				end
				return shared
			end
			local lookup = Cache.Find(private.store, key, Clock.Now())
			local entry = lookup.Entry
			if entry ~= nil then
				if lookup.Fresh then
					local elapsed = Clock.Now() - t0
					if maxBytes ~= nil and #entry.Body > maxBytes then
						local tooLarge = Response.TooLarge(
							finalURL,
							entry.Status,
							entry.StatusText,
							entry.Headers,
							#entry.Body,
							maxBytes,
							0,
							elapsed
						)
						tooLarge.FromCache = true
						private.stats.Errors += 1
						self.OnResponse:Fire(Response.Copy(tooLarge, elapsed, true, 0))
						self.OnError:Fire(Response.Copy(tooLarge, elapsed, true, 0))
						return tooLarge
					end
					local cached = Response.FromReply(
						finalURL,
						entry.Status,
						entry.StatusText,
						entry.Headers,
						entry.Body,
						0,
						elapsed,
						true
					)
					private.stats.CacheHits += 1
					self.OnResponse:Fire(Response.Copy(cached, cached.Elapsed, true, 0))
					return cached
				elseif lookup.CanRevalidate then
					revalidateEntry = entry
					if entry.ETag ~= nil and not Headers.Has(entries, "if-none-match") then
						Headers.Set(entries, "If-None-Match", entry.ETag)
					end
				else
					Cache.Delete(private.store, key)
				end
			end
			local newPending = Cache.BeginPending(private.store, key)
			pendingKey = key
			pendingRef = newPending
		end
	end

	local request: Types.MockRequest = {
		Method = method,
		URL = finalURL,
		Headers = Headers.ToTable(entries),
		Body = body,
		Timeout = timeout,
		Compress = compress,
	}

	local attempt = 1
	local finalResult: Types.Response? = nil
	local finalAttempt = 0
	local entryToStore: Cache.Entry? = nil
	local finalReplyHeaders: Types.ResponseHeaders? = nil
	local finalIs304 = false

	while true do
		if private.limiter ~= nil then
			local waited = private.limiter:Take()
			if waited > 0 then
				private.stats.LimitWaits += 1
				private.stats.LimitWait += waited
			end
		end
		self.OnRequest:Fire({
			Method = method,
			URL = finalURL,
			Attempt = attempt,
		})
		private.stats.Requests += 1
		private.stats.BytesOut += #body
		local reply: Transport.TransportReply
		if private.mock ~= nil then
			reply = private.mock:Send(request)
		else
			reply = Transport.Send(request)
		end

		if reply.OK then
			local status = reply.Status
			local statusText = reply.StatusText
			local replyHeaders = reply.Headers
			private.stats.BytesIn += #reply.Body
			private.jar:Capture(finalURL, replyHeaders, Clock.Epoch())
			if status == 304 and revalidateEntry ~= nil then
				local entry = revalidateEntry
				local mergedHeaders = Headers.MergeResponse(entry.Headers, replyHeaders)
				local replyEtag = Headers.GetResponse(replyHeaders, "etag")
				local etag = if replyEtag ~= nil then replyEtag else entry.ETag
				local noStore = Headers.HasNoStoreResponse(replyHeaders)
				if maxBytes ~= nil and #entry.Body > maxBytes then
					finalResult = Response.TooLarge(
						finalURL,
						entry.Status,
						entry.StatusText,
						mergedHeaders,
						#entry.Body,
						maxBytes,
						attempt,
						Clock.Now() - t0
					)
					finalResult.FromCache = true
					finalAttempt = attempt
					finalReplyHeaders = replyHeaders
					finalIs304 = true
					if noStore then
						if pendingKey ~= nil then
							Cache.Delete(private.store, pendingKey)
						end
						entryToStore = nil
					end
					break
				end
				finalResult = Response.FromReply(
					finalURL,
					entry.Status,
					entry.StatusText,
					mergedHeaders,
					entry.Body,
					attempt,
					Clock.Now() - t0,
					true
				)
				finalAttempt = attempt
				finalReplyHeaders = replyHeaders
				finalIs304 = true
				if noStore then
					if pendingKey ~= nil then
						Cache.Delete(private.store, pendingKey)
					end
					entryToStore = nil
				else
					entryToStore = {
						Status = entry.Status,
						StatusText = entry.StatusText,
						Headers = mergedHeaders,
						Body = entry.Body,
						StoredAt = Clock.Now(),
						TTL = cacheTime,
						ETag = etag,
					}
				end
				private.stats.CacheHits += 1
				break
			elseif maxBytes ~= nil and #reply.Body > maxBytes then
				finalResult = Response.TooLarge(
					finalURL,
					status,
					statusText,
					replyHeaders,
					#reply.Body,
					maxBytes,
					attempt,
					Clock.Now() - t0
				)
				finalAttempt = attempt
				finalReplyHeaders = replyHeaders
				break
			else
				local response = Response.FromReply(
					finalURL,
					status,
					statusText,
					replyHeaders,
					reply.Body,
					attempt,
					Clock.Now() - t0,
					false
				)
				if not response.OK then
					response.Error = Enums.Errors.HttpStatus
				end
				local reason: Types.RetryReason? = nil
				if not response.OK and attempt <= retries and Retry.IsRetryableMethod(method, retryUnsafe) then
					reason = Retry.ClassifyStatus(status)
				end
				if reason ~= nil then
					local retryAfter =
						Retry.RetryAfterSeconds(Headers.GetResponse(replyHeaders, "retry-after"), Clock.Epoch())
					local delay = Retry.Delay(attempt, private.retryWait, retryAfter, Clock.Random())
					if delay ~= nil then
						self.OnRetry:Fire({
							Method = method,
							URL = finalURL,
							Attempt = attempt + 1,
							Delay = delay,
							Reason = reason,
							Status = status,
						})
						private.stats.Retries += 1
						Clock.Sleep(delay)
						attempt += 1
					else
						finalResult = response
						finalAttempt = attempt
						finalReplyHeaders = replyHeaders
						break
					end
				else
					finalResult = response
					finalAttempt = attempt
					finalReplyHeaders = replyHeaders
					break
				end
			end
		else
			local response = Response.Failure(finalURL, reply.Error, reply.ErrorText, attempt, Clock.Now() - t0)
			local reason: Types.RetryReason? = nil
			if attempt <= retries and Retry.IsRetryableMethod(method, retryUnsafe) then
				reason = Retry.ClassifyError(reply.Error)
			end
			if reason ~= nil then
				local delay = Retry.Delay(attempt, private.retryWait, nil, Clock.Random())
				if delay ~= nil then
					self.OnRetry:Fire({
						Method = method,
						URL = finalURL,
						Attempt = attempt + 1,
						Delay = delay,
						Reason = reason,
						Status = nil,
					})
					private.stats.Retries += 1
					Clock.Sleep(delay)
					attempt += 1
				else
					finalResult = response
					finalAttempt = attempt
					finalReplyHeaders = nil
					break
				end
			else
				finalResult = response
				finalAttempt = attempt
				finalReplyHeaders = nil
				break
			end
		end
	end

	local res = finalResult :: Types.Response
	res.URL = finalURL
	res.Elapsed = Clock.Now() - t0
	res.Attempts = finalAttempt
	res.FromCache = finalIs304
	res.Data = nil
	res.JSON = Response.Methods.JSON
	res.Header = Response.Methods.Header

	if pendingKey ~= nil and pendingRef ~= nil then
		if finalIs304 then
			if finalReplyHeaders ~= nil and Headers.HasNoStoreResponse(finalReplyHeaders) then
				Cache.Delete(private.store, pendingKey)
				entryToStore = nil
			end
		elseif res.OK then
			local replyHeaders = finalReplyHeaders
			if replyHeaders ~= nil and Headers.HasNoStoreResponse(replyHeaders) then
				Cache.Delete(private.store, pendingKey)
				entryToStore = nil
			elseif res.Status ~= nil and (res.Status :: number) >= 200 and (res.Status :: number) < 300 then
				local status = res.Status :: number
				entryToStore = {
					Status = status,
					StatusText = res.StatusText or "",
					Headers = copyResponseHeaders(res.Headers),
					Body = res.Body,
					StoredAt = Clock.Now(),
					TTL = cacheTime,
					ETag = Headers.GetResponse(res.Headers, "etag"),
				}
			else
				entryToStore = nil
			end
		else
			entryToStore = nil
		end
		Cache.FinishPending(private.store, pendingKey, pendingRef, res, entryToStore)
	end

	if not res.OK then
		private.stats.Errors += 1
	end
	self.OnResponse:Fire(Response.Copy(res, res.Elapsed, res.FromCache, res.Attempts))
	if not res.OK then
		self.OnError:Fire(Response.Copy(res, res.Elapsed, res.FromCache, res.Attempts))
	end
	return res
end

--[=[
	Runs a list of requests with limited concurrency. Replies keep list order.
	A bad item fills its slot with a failed response. A bad list or limit throws.

	@within Session
	@param list { ParallelItem }
	@param options ParallelOptions?
	@return { Response }
]=]
function PublicMethods.Parallel(
	self: Session,
	list: { Types.ParallelItem },
	options: Types.ParallelOptions?
): { Types.Response }
	if type(list) ~= "table" then
		error("LewaHTTP.Session:Parallel: list must be a table.", 2)
	end
	if options ~= nil and type(options) ~= "table" then
		error("LewaHTTP.Session:Parallel: options must be a table.", 2)
	end
	local limit = 4
	if options ~= nil and options.limit ~= nil then
		local value = options.limit
		if type(value) ~= "number" or not isFinite(value) or value % 1 ~= 0 or value < 1 then
			error("LewaHTTP.Session:Parallel: limit must be a whole number 1 or more.", 2)
		end
		limit = value
	end
	local private = Private[self]
	local worker = function(item: Types.ParallelItem): Types.Response
		if type(item) ~= "table" then
			local t0 = Clock.Now()
			private.stats.Calls += 1
			return private:BadResponse(self, Enums.Errors.BadOptions, "Parallel item must be a table.", "", t0)
		end
		for key in pairs(item) do
			if type(key) ~= "string" or PARALLEL_ITEM_KEYS[key] ~= true then
				local t0 = Clock.Now()
				private.stats.Calls += 1
				local itemURL = if type(item.url) == "string" then item.url else ""
				return private:BadResponse(
					self,
					Enums.Errors.BadOptions,
					"Parallel item has unknown field " .. tostring(key) .. ".",
					itemURL,
					t0
				)
			end
		end
		return PublicMethods.Request(self, item.method, item.url, item.options)
	end
	return Scheduler.Map(list, limit, worker)
end

--[=[
	Sends a GET request.

	@within Session
	@param url string
	@param options Options?
	@return Response
]=]
function PublicMethods.Get(self: Session, url: string, options: Types.Options?): Types.Response
	return PublicMethods.Request(self, Enums.Methods.Get, url, options)
end

--[=[
	Sends a POST request.

	@within Session
	@param url string
	@param options Options?
	@return Response
]=]
function PublicMethods.Post(self: Session, url: string, options: Types.Options?): Types.Response
	return PublicMethods.Request(self, Enums.Methods.Post, url, options)
end

--[=[
	Sends a PUT request.

	@within Session
	@param url string
	@param options Options?
	@return Response
]=]
function PublicMethods.Put(self: Session, url: string, options: Types.Options?): Types.Response
	return PublicMethods.Request(self, Enums.Methods.Put, url, options)
end

--[=[
	Sends a PATCH request.

	@within Session
	@param url string
	@param options Options?
	@return Response
]=]
function PublicMethods.Patch(self: Session, url: string, options: Types.Options?): Types.Response
	return PublicMethods.Request(self, Enums.Methods.Patch, url, options)
end

--[=[
	Sends a DELETE request.

	@within Session
	@param url string
	@param options Options?
	@return Response
]=]
function PublicMethods.Delete(self: Session, url: string, options: Types.Options?): Types.Response
	return PublicMethods.Request(self, Enums.Methods.Delete, url, options)
end

--[=[
	Sends a HEAD request. HEAD cannot have a body.

	@within Session
	@param url string
	@param options Options?
	@return Response
]=]
function PublicMethods.Head(self: Session, url: string, options: Types.Options?): Types.Response
	return PublicMethods.Request(self, Enums.Methods.Head, url, options)
end

--[=[
	Sends an OPTIONS request.

	@within Session
	@param url string
	@param options Options?
	@return Response
]=]
function PublicMethods.Options(self: Session, url: string, options: Types.Options?): Types.Response
	return PublicMethods.Request(self, Enums.Methods.Options, url, options)
end

local function requestPromise(run: () -> Types.Response): PromiseModule.Promise
	return PromiseModule.new(function(resolve: (Types.Response) -> (), reject: (Types.Response) -> ())
		task.spawn(function()
			local res = run()
			if res.OK then
				resolve(res)
			else
				reject(res)
			end
		end)
	end)
end

--[=[
	Sends a GET request as a Promise. Resolves with Response when OK is true;
	rejects with the failed Response otherwise.

	@within Session
	@param url string
	@param options Options?
	@return Promise
]=]
function PublicMethods.GetPromise(self: Session, url: string, options: Types.Options?): PromiseModule.Promise
	return requestPromise(function()
		return PublicMethods.Get(self, url, options)
	end)
end

--[=[
	Sends a POST request as a Promise.

	@within Session
	@param url string
	@param options Options?
	@return Promise
]=]
function PublicMethods.PostPromise(self: Session, url: string, options: Types.Options?): PromiseModule.Promise
	return requestPromise(function()
		return PublicMethods.Post(self, url, options)
	end)
end

--[=[
	Sends a PUT request as a Promise.

	@within Session
	@param url string
	@param options Options?
	@return Promise
]=]
function PublicMethods.PutPromise(self: Session, url: string, options: Types.Options?): PromiseModule.Promise
	return requestPromise(function()
		return PublicMethods.Put(self, url, options)
	end)
end

--[=[
	Sends a PATCH request as a Promise.

	@within Session
	@param url string
	@param options Options?
	@return Promise
]=]
function PublicMethods.PatchPromise(self: Session, url: string, options: Types.Options?): PromiseModule.Promise
	return requestPromise(function()
		return PublicMethods.Patch(self, url, options)
	end)
end

--[=[
	Sends a DELETE request as a Promise.

	@within Session
	@param url string
	@param options Options?
	@return Promise
]=]
function PublicMethods.DeletePromise(self: Session, url: string, options: Types.Options?): PromiseModule.Promise
	return requestPromise(function()
		return PublicMethods.Delete(self, url, options)
	end)
end

--[=[
	Sends a HEAD request as a Promise.

	@within Session
	@param url string
	@param options Options?
	@return Promise
]=]
function PublicMethods.HeadPromise(self: Session, url: string, options: Types.Options?): PromiseModule.Promise
	return requestPromise(function()
		return PublicMethods.Head(self, url, options)
	end)
end

--[=[
	Sends an OPTIONS request as a Promise.

	@within Session
	@param url string
	@param options Options?
	@return Promise
]=]
function PublicMethods.OptionsPromise(self: Session, url: string, options: Types.Options?): PromiseModule.Promise
	return requestPromise(function()
		return PublicMethods.Options(self, url, options)
	end)
end

--[=[
	Sends a request with any method as a Promise.

	@within Session
	@param method Method
	@param url string
	@param options Options?
	@return Promise
]=]
function PublicMethods.RequestPromise(
	self: Session,
	method: Types.Method,
	url: string,
	options: Types.Options?
): PromiseModule.Promise
	return requestPromise(function()
		return PublicMethods.Request(self, method, url, options)
	end)
end

--[=[
	Returns a new frozen copy of the session counters.

	@within Session
	@return Stats
]=]
function PublicMethods.Stats(self: Session): Types.Stats
	local stats = Private[self].stats
	return table.freeze({
		Calls = stats.Calls,
		Requests = stats.Requests,
		Retries = stats.Retries,
		CacheHits = stats.CacheHits,
		Shared = stats.Shared,
		BytesIn = stats.BytesIn,
		BytesOut = stats.BytesOut,
		Errors = stats.Errors,
		LimitWaits = stats.LimitWaits,
		LimitWait = stats.LimitWait,
	})
end

--[=[
	Clears stored cache entries and bumps the cache generation. In-flight calls
	from the old generation still wake waiters but do not store.

	@within Session
	@return ()
]=]
function PublicMethods.ClearCache(self: Session): ()
	Cache.Clear(Private[self].store)
end

--[=[
	Creates a session from one config table. Bad config throws.

	@within Session
	@param config Config?
	@return Session
]=]
function Exposed.new(config: ConfigModule.Config?): Session
	local settings = ConfigModule.Validate(config)
	local self = setmetatable({} :: Public, PublicAPI)
	self.OnRequest = (SignalModule :: () -> SignalModule.Signal<Types.RequestInfo>)()
	self.OnResponse = (SignalModule :: () -> SignalModule.Signal<Types.Response>)()
	self.OnRetry = (SignalModule :: () -> SignalModule.Signal<Types.RetryInfo>)()
	self.OnError = (SignalModule :: () -> SignalModule.Signal<Types.Response>)()
	local private = setmetatable({} :: Private, PrivateAPI)
	private.base = settings.base
	private.headers = settings.headers
	private.auth = settings.auth
	private.timeout = settings.timeout
	private.retries = settings.retries
	private.retryWait = settings.retryWait
	private.limiter = settings.limiter
	private.cacheTime = settings.cache
	private.maxBytes = settings.maxBytes
	private.compress = settings.compress
	private.jar = settings.jar
	private.mock = settings.mock
	private.store = Cache.New()
	private.stats = {
		Calls = 0,
		Requests = 0,
		Retries = 0,
		CacheHits = 0,
		Shared = 0,
		BytesIn = 0,
		BytesOut = 0,
		Errors = 0,
		LimitWaits = 0,
		LimitWait = 0,
	}
	Private[self] = private
	table.freeze(self)
	return self
end

table.freeze(PublicAPI)
table.freeze(PrivateAPI)

return table.freeze(Exposed)
