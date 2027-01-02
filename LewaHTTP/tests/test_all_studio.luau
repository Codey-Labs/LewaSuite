-- Roblox Studio test module. Deploy as a ModuleScript, then call:
--   require(game:GetService("ReplicatedStorage").LewaHTTPStudioTest)()
-- It requires ReplicatedStorage.LewaHTTP and checks its bundled Signal and Promise children.
local function run(): (number, number, { string })
	local node = script.Parent:WaitForChild("LewaHTTP", 5)
	local checks = 0
	local failed = 0
	local failures: { string } = {}

	local function check(condition: boolean, label: string): boolean
		checks += 1
		if not condition then
			failed += 1
			failures[#failures + 1] = label
			print("  FAIL: " .. label)
		end
		return condition
	end

	local function eq(actual, expected, label: string): boolean
		if actual == expected then
			checks += 1
			return true
		end
		checks += 1
		failed += 1
		local detail = label .. ": expected " .. tostring(expected) .. ", got " .. tostring(actual)
		failures[#failures + 1] = detail
		print("  FAIL: " .. detail)
		return false
	end

	local function throws(fn, label: string): boolean
		local ok = pcall(fn)
		return check(not ok, label)
	end

	local function waitUntil(predicate: () -> boolean, timeoutSeconds: number?): boolean
		local deadline = os.clock() + (timeoutSeconds or 2)
		while not predicate() do
			if os.clock() > deadline then
				return false
			end
			task.wait()
		end
		return true
	end

	print("[LewaHTTP][studio] starting Roblox tests")

	if not check(node ~= nil, "ReplicatedStorage.LewaHTTP exists") then
		print("[LewaHTTP][studio] missing module; stopping")
		return checks, failed, failures
	end

	local loadOk, L = pcall(require, node)
	if not check(loadOk, "LewaHTTP loads: " .. tostring(L)) then
		print("[LewaHTTP][studio] load failed; stopping")
		return checks, failed, failures
	end

	local E = L.Enums
	local Clock = require(node.Support.Clock)
	local signalFactory = require(node.Signal)
	local promiseLibrary = require(node.Promise)
	check(type(signalFactory) == "function", "LewaHTTP.Signal factory loads")
	check(type(promiseLibrary.new) == "function", "LewaHTTP.Promise loads")
	eq(L.Version, "1.0.0", "Version is 1.0.0")
	check(table.isfrozen(L), "LewaHTTP module table frozen")
	check(table.isfrozen(E), "Enums table frozen")

	-- Clock -------------------------------------------------------------------
	local clockStart = Clock.Now()
	task.wait(0.05)
	check(Clock.Now() > clockStart, "Clock.Now advances during task.wait")
	check(type(Clock.Epoch()) == "number", "Clock.Epoch returns number")
	check(type(Clock.Random()) == "number", "Clock.Random returns number")

	-- Enums -------------------------------------------------------------------
	local groups = {
		{ "Methods", { "Get", "Post", "Put", "Patch", "Delete", "Head", "Options" } },
		{
			"Errors",
			{
				"HttpStatus",
				"Timeout",
				"Network",
				"HttpDisabled",
				"RateLimited",
				"TooLarge",
				"BadURL",
				"BadHeader",
				"BadBody",
				"BadOptions",
			},
		},
		{ "RetryReasons", { "Timeout", "Network", "RateLimited", "RequestTimeout", "ServerError" } },
		{ "AuthKinds", { "Basic", "Bearer" } },
		{ "Compression", { "None", "Gzip" } },
	}
	local seen = {}
	local totalSymbols = 0
	for _, group in ipairs(groups) do
		local groupTable = E[group[1]]
		check(type(groupTable) == "table", "enum group exists: " .. group[1])
		check(table.isfrozen(groupTable), "enum group frozen: " .. group[1])
		local count = 0
		for _ in pairs(groupTable) do
			count += 1
		end
		eq(count, #group[2], "enum group member count: " .. group[1])
		for _, memberName in ipairs(group[2]) do
			local symbol = groupTable[memberName]
			check(symbol ~= nil, "enum member exists: " .. group[1] .. "." .. memberName)
			if symbol ~= nil then
				eq(tostring(symbol), "LewaHTTP." .. group[1] .. "." .. memberName, "enum tostring: " .. memberName)
				check(seen[symbol] == nil, "enum symbol unique: " .. group[1] .. "." .. memberName)
				seen[symbol] = true
				totalSymbols += 1
				check(symbol == groupTable[memberName], "enum identity: " .. memberName)
			end
		end
	end
	eq(totalSymbols, 26, "all enum symbols present")
	check(E.Methods.Get ~= E.Errors.Timeout, "symbols in different groups differ")
	check(E.Methods.Get ~= "Get", "symbol is not a string")

	-- Config validation -------------------------------------------------------
	check(L.New({}) ~= nil, "New with defaults builds a session")
	throws(function()
		L.New({ hooks = {} })
	end, "New rejects unknown field")
	throws(function()
		L.New({ timeout = 0 })
	end, "New rejects bad timeout")
	throws(function()
		L.New({ base = "http://x.com" })
	end, "New rejects http base")
	throws(function()
		L.New({}).OnRequest = "bad"
	end, "session public table is readonly")
	local jarSession = L.New({})
	check(jarSession.OnRequest ~= nil, "session has OnRequest signal")
	check(jarSession.OnResponse ~= nil, "session has OnResponse signal")
	check(jarSession.OnRetry ~= nil, "session has OnRetry signal")
	check(jarSession.OnError ~= nil, "session has OnError signal")

	-- Mock session basics -----------------------------------------------------
	local mock = L.Mock()
	mock:Reply(E.Methods.Get, "https://studio.test/get", {
		Status = 200,
		StatusText = "OK",
		Headers = { ["Content-Type"] = "application/json", ["X-Reply"] = "yes" },
		Body = '{"a":1,"name":"Ada"}',
	})
	mock:Reply(E.Methods.Get, "https://studio.test/notfound", { Status = 404, Body = "missing" })
	mock:Reply(E.Methods.Post, "https://studio.test/echo", function(request)
		return {
			Status = 200,
			Headers = { ["X-Echo-Type"] = tostring(request.Headers["Content-Type"]) },
			Body = request.Body,
		}
	end)
	mock:Reply(E.Methods.Post, "https://studio.test/login", {
		Status = 200,
		Headers = { ["Set-Cookie"] = "sid=abc; Path=/; Secure; HttpOnly" },
		Body = "logged in",
	})
	mock:Reply(E.Methods.Get, "https://studio.test/profile", function(request)
		return { Status = 200, Body = tostring(request.Headers.Cookie) }
	end)
	mock:Reply(E.Methods.Post, "https://studio.test/other", { Status = 200, Body = "other" })
	mock:Reply(E.Methods.Get, "https://studio.test/other", { Status = 200, Body = "other" })
	mock:Reply(E.Methods.Post, "https://studio.test/retry", { Status = 500, Body = "fail" })
	local retryAttempts = 0
	mock:Reply(E.Methods.Get, "https://studio.test/retry", function()
		retryAttempts += 1
		if retryAttempts == 1 then
			return { Status = 500, Body = "first" }
		end
		return { Status = 200, Body = "second" }
	end)
	mock:Reply(E.Methods.Get, "https://studio.test/long", {
		Status = 503,
		Headers = { ["Retry-After"] = "60" },
		Body = "busy",
	})
	local etagCalls = 0
	mock:Reply(E.Methods.Get, "https://studio.test/etag", function(request)
		etagCalls += 1
		if etagCalls == 1 then
			return { Status = 200, Headers = { ETag = '"v1"' }, Body = "cached body" }
		end
		check(request.Headers["If-None-Match"] == '"v1"', "ETag revalidation sends If-None-Match")
		return { Status = 304, Headers = { ["X-New"] = "new" }, Body = "" }
	end)
	mock:Reply(E.Methods.Get, "https://studio.test/slow", {
		Status = 200,
		Body = "slow body",
		Delay = 0.05,
	})

	local session = L.New({ mock = mock, retries = 0 })
	local res = session:Get("https://studio.test/get")
	check(res.OK, "GET returns OK")
	eq(res.Status, 200, "GET status")
	eq(res.StatusText, "OK", "GET status text")
	eq(res.Body, '{"a":1,"name":"Ada"}', "GET body")
	eq(res.Size, 20, "GET size")
	eq(res.Attempts, 1, "GET attempts")
	eq(res.FromCache, false, "GET not cached")
	check(res.Elapsed >= 0, "GET elapsed nonnegative")
	eq(res.Error, nil, "GET error nil")
	eq(res:Header("x-reply"), "yes", "Header case-insensitive")
	eq(res:Header("X-REPLY"), "yes", "Header uppercase")
	local decoded = res:JSON()
	check(type(decoded) == "table" and decoded.name == "Ada" and decoded.a == 1, "JSON decodes response")
	check(res.Data == decoded, "JSON caches Data")
	local decodedAgain = res:JSON()
	check(decodedAgain == decoded, "JSON second call returns cached value")

	local notFound = session:Get("https://studio.test/notfound")
	check(not notFound.OK, "404 not OK")
	eq(notFound.Status, 404, "404 status kept")
	eq(notFound.Error, E.Errors.HttpStatus, "404 error HttpStatus")
	eq(notFound.Body, "missing", "404 body kept")
	eq(notFound.Attempts, 1, "404 attempts")

	local callsBeforeBad = #mock:Calls()
	local badMethod = session:Request("GET", "https://studio.test/get")
	eq(badMethod.Error, E.Errors.BadOptions, "string method BadOptions")
	eq(badMethod.Attempts, 0, "bad method attempts 0")
	local badUrl = session:Get("http://bad.test/x")
	eq(badUrl.Error, E.Errors.BadURL, "http URL BadURL")
	eq(badUrl.Attempts, 0, "bad URL attempts 0")
	local badOption = session:Get("https://studio.test/get", { timeout = 0 })
	eq(badOption.Error, E.Errors.BadOptions, "bad timeout option BadOptions")
	local badBody = session:Post("https://studio.test/echo", { body = "x", json = { a = 1 } })
	eq(badBody.Error, E.Errors.BadBody, "two body fields BadBody")
	local getBody = session:Get("https://studio.test/get", { body = "x" })
	eq(getBody.Error, E.Errors.BadBody, "GET body BadBody")
	local badHeader = session:Get("https://studio.test/get", { headers = { ["X-Test"] = "a\r\nb" } })
	eq(badHeader.Error, E.Errors.BadHeader, "CRLF header BadHeader")
	local lockedHeader = session:Get("https://studio.test/get", { headers = { Host = "x" } })
	eq(lockedHeader.Error, E.Errors.BadHeader, "locked header BadHeader")
	eq(#mock:Calls(), callsBeforeBad, "bad input sends no request")

	local stats = session:Stats()
	eq(stats.Calls, 9, "stats Calls includes bad input")
	check(stats.Errors >= 7, "stats Errors counts failures")
	eq(stats.Requests, 2, "stats Requests counts sent tries")
	eq(stats.BytesIn, 20 + 7, "stats BytesIn")
	check(table.isfrozen(stats), "Stats copy frozen")

	-- Bodies and auth ---------------------------------------------------------
	local jsonRes = session:Post("https://studio.test/echo", { json = { name = "Ada" } })
	eq(jsonRes:Header("X-Echo-Type"), "application/json", "JSON content type")
	local jsonBody = jsonRes:JSON()
	check(type(jsonBody) == "table" and jsonBody.name == "Ada", "JSON request body encoded")

	local formRes = session:Post("https://studio.test/echo", { form = { a = "two words", flag = false } })
	eq(formRes:Header("X-Echo-Type"), "application/x-www-form-urlencoded", "form content type")
	eq(formRes.Body, "a=two+words&flag=false", "form body encoded")

	local filesRes = session:Post("https://studio.test/echo", {
		files = { { Field = "file", Name = "a.txt", ContentType = "text/plain", Data = "hello" } },
	})
	local filesType = filesRes:Header("X-Echo-Type")
	check(
		filesType ~= nil and string.find(filesType, "^multipart/form%-data; boundary=LewaHTTP%-") ~= nil,
		"multipart content type with boundary"
	)
	local boundary = string.match(filesType or "", "boundary=(.*)$")
	check(
		boundary ~= nil and string.find(filesRes.Body, "--" .. tostring(boundary) .. "\r\n", 1, true) ~= nil,
		"multipart body has boundary"
	)
	check(
		string.find(filesRes.Body, 'Content-Disposition: form-data; name="file"; filename="a.txt"', 1, true) ~= nil,
		"multipart disposition"
	)
	check(
		string.find(filesRes.Body, "Content-Type: text/plain\r\n\r\nhello", 1, true) ~= nil,
		"multipart content type and data"
	)
	check(string.find(filesRes.Body, "--" .. tostring(boundary) .. "--", 1, true) ~= nil, "multipart closing boundary")

	local rawRes = session:Post("https://studio.test/echo", {
		body = "raw text",
		headers = { ["Content-Type"] = "text/plain" },
	})
	eq(rawRes.Body, "raw text", "raw body sent")
	eq(rawRes:Header("X-Echo-Type"), "text/plain", "raw body content type")

	local bearer = L.Bearer("session-token")
	local basic = L.Basic("user", "pass")
	eq(basic.Kind, E.AuthKinds.Basic, "Basic auth kind")
	eq(basic.Value, "Basic dXNlcjpwYXNz", "Basic auth value")
	eq(bearer.Kind, E.AuthKinds.Bearer, "Bearer auth kind")
	eq(bearer.Value, "Bearer session-token", "Bearer auth value")
	check(table.isfrozen(bearer), "Bearer auth frozen")
	throws(function()
		L.Basic("bad:user", "pass")
	end, "Basic rejects colon in user")
	throws(function()
		L.Bearer("")
	end, "Bearer rejects empty token")
	throws(function()
		L.Bearer("bad\ntoken")
	end, "Bearer rejects newline")

	local authMock = L.Mock()
	authMock:Reply(E.Methods.Get, "https://studio.test/auth", function(request)
		return { Status = 200, Body = tostring(request.Headers.Authorization) }
	end)
	local authSession = L.New({
		mock = authMock,
		retries = 0,
		headers = { Authorization = "SessionHeader" },
		auth = bearer,
	})
	eq(authSession:Get("https://studio.test/auth").Body, "Bearer session-token", "session auth beats session header")
	eq(
		authSession:Get("https://studio.test/auth", { headers = { Authorization = "CallHeader" } }).Body,
		"CallHeader",
		"call header beats session auth"
	)
	eq(
		authSession:Get("https://studio.test/auth", { auth = basic, headers = { Authorization = "CallHeader" } }).Body,
		"Basic dXNlcjpwYXNz",
		"call auth beats call header"
	)

	-- Cookies -----------------------------------------------------------------
	local jar = L.Jar()
	local cookieSession = L.New({ mock = mock, cookies = jar, retries = 0 })
	cookieSession:Post("https://studio.test/login")
	eq(jar:Get("sid"), "abc", "Set-Cookie captured in Jar")
	eq(jar:Count(), 1, "Jar Count")
	eq(cookieSession:Get("https://studio.test/profile").Body, "sid=abc", "Jar cookie sent automatically")
	eq(
		cookieSession:Get("https://studio.test/profile", { headers = { Cookie = "manual=1" } }).Body,
		"manual=1",
		"manual Cookie header wins"
	)
	check(jar:Set("studio.test", "manual", "2"), "Jar Set good")
	eq(jar:Get("manual"), "2", "Jar Get")
	check(not jar:Set("bad host!", "a", "b"), "Jar Set bad host false")
	check(not jar:Set("studio.test", "bad name", "b"), "Jar Set bad name false")
	check(not jar:Set("studio.test", "a", "bad;value"), "Jar Set bad value false")
	check(jar:Remove("manual"), "Jar Remove true")
	check(not jar:Remove("manual"), "Jar Remove missing false")
	local jarCookies = jar:All()
	eq(#jarCookies, 1, "Jar All count")
	jarCookies[1].Value = "mutated"
	eq(jar:Get("sid"), "abc", "Jar All returns copies")
	jar:Clear()
	eq(jar:Count(), 0, "Jar Clear")

	local foreignJar = L.Jar()
	local foreignMock = L.Mock()
	foreignMock:Reply(E.Methods.Get, "https://studio.test/foreign", {
		Status = 200,
		Headers = { ["Set-Cookie"] = "bad=1; Domain=other.com; Path=/" },
	})
	L.New({ mock = foreignMock, cookies = foreignJar, retries = 0 }):Get("https://studio.test/foreign")
	eq(foreignJar:Count(), 0, "foreign domain cookie rejected")

	-- Cache ------------------------------------------------------------------
	local cacheMock = L.Mock()
	cacheMock:Reply(E.Methods.Get, "https://studio.test/cache", { Status = 200, Body = "cache body" })
	cacheMock:Reply(E.Methods.Post, "https://studio.test/cache", { Status = 200, Body = "post body" })
	local cacheSession = L.New({ mock = cacheMock, cache = 60, retries = 0 })
	local fresh1 = cacheSession:Get("https://studio.test/cache")
	local fresh2 = cacheSession:Get("https://studio.test/cache")
	eq(fresh1.FromCache, false, "first cached GET not from cache")
	eq(fresh2.FromCache, true, "second cached GET from cache")
	eq(fresh2.Attempts, 0, "cache hit attempts 0")
	eq(fresh2.Body, "cache body", "cache hit body")
	eq(#cacheMock:Calls(), 1, "cache hit sends no request")
	eq(cacheSession:Stats().CacheHits, 1, "stats CacheHits")
	local skipped = cacheSession:Get("https://studio.test/cache", { cache = 0 })
	eq(skipped.FromCache, false, "cache=0 skips cache")
	eq(skipped.Attempts, 1, "cache=0 attempts 1")
	eq(#cacheMock:Calls(), 2, "cache=0 sends request")
	cacheSession:Post("https://studio.test/cache", { body = "x" })
	local postAgain = cacheSession:Post("https://studio.test/cache", { body = "x" })
	eq(postAgain.FromCache, false, "POST never cached")
	eq(#cacheMock:Calls(), 4, "POST sends each time")

	local etagSession = L.New({ mock = mock, cache = 0.05, retries = 0 })
	local etagFirst = etagSession:Get("https://studio.test/etag")
	eq(etagFirst.Body, "cached body", "ETag first body")
	task.wait(0.08)
	local etagSecond = etagSession:Get("https://studio.test/etag")
	eq(etagSecond.OK, true, "304 revalidation OK")
	eq(etagSecond.FromCache, true, "304 cached copy")
	eq(etagSecond.Attempts, 1, "304 attempts 1")
	eq(etagSecond.Status, 200, "304 keeps status")
	eq(etagSecond.Body, "cached body", "304 keeps body")
	eq(etagSecond:Header("X-New"), "new", "304 merges headers")
	eq(etagSecond:Header("ETag"), '"v1"', "304 keeps ETag")

	local sharedMock = L.Mock()
	sharedMock:Reply(E.Methods.Get, "https://studio.test/shared", {
		Status = 200,
		Body = "shared body",
		Delay = 0.04,
	})
	local sharedSession = L.New({ mock = sharedMock, cache = 60, retries = 0 })
	local sharedResults = {}
	local sharedDone = 0
	task.spawn(function()
		sharedResults[1] = sharedSession:Get("https://studio.test/shared")
		sharedDone += 1
	end)
	check(
		waitUntil(function()
			return #sharedMock:Calls() >= 1
		end),
		"shared mock call started"
	)
	task.spawn(function()
		sharedResults[2] = sharedSession:Get("https://studio.test/shared")
		sharedDone += 1
	end)
	check(
		waitUntil(function()
			return sharedDone == 2
		end),
		"shared in-flight calls finished"
	)
	if sharedDone == 2 then
		eq(sharedResults[1].OK, true, "shared owner OK")
		eq(sharedResults[2].OK, true, "shared waiter OK")
		eq(sharedResults[2].FromCache, true, "shared waiter FromCache")
		eq(sharedResults[2].Attempts, 0, "shared waiter attempts 0")
		eq(sharedResults[2].Body, "shared body", "shared waiter body")
	end
	eq(#sharedMock:Calls(), 1, "shared calls send one request")
	eq(sharedSession:Stats().Shared, 1, "shared stats Shared")
	cacheSession:ClearCache()
	local afterClear = cacheSession:Get("https://studio.test/cache")
	eq(afterClear.FromCache, false, "ClearCache removes entry")

	-- Retries -----------------------------------------------------------------
	local retrySession = L.New({ mock = mock, retries = 1, retryWait = 0 })
	local retried = retrySession:Get("https://studio.test/retry")
	eq(retried.OK, true, "GET retry succeeds")
	eq(retried.Attempts, 2, "GET retry attempts 2")
	eq(retried.Body, "second", "GET retry body")
	local postFail = retrySession:Post("https://studio.test/retry")
	eq(postFail.Error, E.Errors.HttpStatus, "POST 500 HttpStatus")
	eq(postFail.Attempts, 1, "POST not retried without retryUnsafe")
	local longWait = retrySession:Get("https://studio.test/long")
	eq(longWait.Error, E.Errors.HttpStatus, "Retry-After 60 fails")
	eq(longWait.Attempts, 1, "Retry-After over 30 stops retries")
	eq(retrySession:Stats().Retries, 1, "stats Retries")

	-- Limiter -----------------------------------------------------------------
	local limiter = L.Limiter(6000, 1)
	local limiterSession = L.New({ mock = mock, limiter = limiter, retries = 0 })
	limiterSession:Get("https://studio.test/other")
	limiterSession:Get("https://studio.test/other")
	eq(limiterSession:Stats().LimitWaits, 1, "shared limiter records wait")
	check(limiterSession:Stats().LimitWait > 0, "shared limiter wait positive")
	check(limiter:TryTake() == false or limiter:TryTake() == true, "Limiter TryTake returns boolean")
	check(limiter:Available() >= 0, "Limiter Available nonnegative")

	-- Parallel ----------------------------------------------------------------
	local parallelMock = L.Mock()
	parallelMock:Reply(E.Methods.Get, "https://studio.test/fast", { Status = 200, Body = "fast" })
	parallelMock:Reply(E.Methods.Get, "https://studio.test/slowp", { Status = 200, Body = "slowp", Delay = 0.03 })
	local parallelSession = L.New({ mock = parallelMock, retries = 0 })
	local parallelDone = false
	local parallelOk = false
	local parallelResults
	task.spawn(function()
		local ok, value = pcall(function()
			return parallelSession:Parallel({
				{ method = E.Methods.Get, url = "https://studio.test/slowp" },
				{ method = E.Methods.Get, url = "https://studio.test/fast" },
				"bad item",
			}, { limit = 2 })
		end)
		parallelOk = ok
		if ok then
			parallelResults = value
		end
		parallelDone = true
	end)
	check(
		waitUntil(function()
			return parallelDone
		end),
		"Parallel finished"
	)
	if parallelOk and parallelResults ~= nil then
		eq(#parallelResults, 3, "Parallel result count")
		eq(parallelResults[1].Body, "slowp", "Parallel keeps order 1")
		eq(parallelResults[2].Body, "fast", "Parallel keeps order 2")
		eq(parallelResults[3].Error, E.Errors.BadOptions, "Parallel bad item Error BadOptions")
	else
		check(false, "Parallel call succeeded: " .. tostring(parallelOk))
	end

	-- Signals -----------------------------------------------------------------
	local signalMock = L.Mock()
	signalMock:Reply(E.Methods.Get, "https://studio.test/signal", { Status = 200, Body = "signal" })
	local signalSession = L.New({ mock = signalMock, retries = 0 })
	local requests = {}
	local responses = {}
	local errors = {}
	local connection1 = signalSession.OnRequest:Connect(function(info)
		requests[#requests + 1] = info
	end)
	local connection2 = signalSession.OnResponse:Connect(function(payload)
		responses[#responses + 1] = payload
	end)
	local connection3 = signalSession.OnError:Connect(function(payload)
		errors[#errors + 1] = payload
	end)
	local signalRes = signalSession:Get("https://studio.test/signal")
	check(
		waitUntil(function()
			return #requests == 1 and #responses == 1
		end),
		"real Signal fires OnRequest and OnResponse"
	)
	eq(requests[1].Attempt, 1, "real Signal OnRequest Attempt")
	eq(requests[1].Method, E.Methods.Get, "real Signal OnRequest Method")
	eq(requests[1].URL, "https://studio.test/signal", "real Signal OnRequest URL")
	check(responses[1] ~= signalRes, "real Signal payload is a copy")
	responses[1].Headers["X-Mut"] = "1"
	eq(signalRes.Headers["X-Mut"], nil, "real Signal payload copy isolates response")
	eq(#errors, 0, "success fires no OnError")
	connection1:Disconnect()
	connection2:Disconnect()
	connection3:Disconnect()

	local failSignalSession = L.New({ mock = mock, retries = 0 })
	local failOrder = {}
	local failResponses = {}
	local failErrors = {}
	failSignalSession.OnResponse:Connect(function(payload)
		failOrder[#failOrder + 1] = "response"
		failResponses[#failResponses + 1] = payload
	end)
	failSignalSession.OnError:Connect(function(payload)
		failOrder[#failOrder + 1] = "error"
		failErrors[#failErrors + 1] = payload
	end)
	failSignalSession:Get("https://studio.test/notfound")
	check(
		waitUntil(function()
			return #failOrder == 2
		end),
		"real Signal failure signals fire"
	)
	eq(failOrder[1], "response", "real Signal OnResponse before OnError")
	eq(failOrder[2], "error", "real Signal OnError after OnResponse")
	eq(failResponses[1].Error, E.Errors.HttpStatus, "real Signal failure payload error")
	eq(failErrors[1].Status, 404, "real Signal failure payload status")

	local throwSession = L.New({ mock = mock, retries = 0 })
	throwSession.OnResponse:Connect(function()
		error("studio listener failure")
	end)
	local throwRes = throwSession:Get("https://studio.test/get")
	check(throwRes.OK, "throwing real Signal listener does not fail call")

	local slowSession = L.New({ mock = mock, retries = 0 })
	local slowListenerStarted = false
	local slowListenerFinished = false
	slowSession.OnResponse:Connect(function()
		slowListenerStarted = true
		task.wait(0.08)
		slowListenerFinished = true
	end)
	local slowStart = os.clock()
	local slowCallRes = slowSession:Get("https://studio.test/get")
	local slowElapsed = os.clock() - slowStart
	check(slowCallRes.OK, "slow listener call OK")
	check(slowElapsed < 0.05, "slow real Signal listener does not delay call")
	check(
		waitUntil(function()
			return slowListenerStarted and slowListenerFinished
		end),
		"slow real Signal listener finishes later"
	)

	-- Promises ----------------------------------------------------------------
	local function awaitPromise(promise)
		local done = false
		local awaitOk = nil
		local awaitValue = nil
		task.spawn(function()
			awaitOk, awaitValue = promise:await()
			done = true
		end)
		check(
			waitUntil(function()
				return done
			end),
			"Promise await finished"
		)
		return awaitOk, awaitValue
	end

	local promiseMock = L.Mock()
	promiseMock:Reply(E.Methods.Get, "https://studio.test/promise", { Status = 200, Body = "promise body" })
	promiseMock:Reply(E.Methods.Get, "https://studio.test/promise-missing", { Status = 404, Body = "missing" })
	local promiseAttempts = 0
	promiseMock:Reply(E.Methods.Get, "https://studio.test/promise-retry", function()
		promiseAttempts += 1
		if promiseAttempts == 1 then
			return { Status = 500, Body = "fail" }
		end
		return { Status = 200, Body = "recovered" }
	end)
	promiseMock:Reply(E.Methods.Get, "https://studio.test/promise-slow", {
		Status = 200,
		Body = "slow promise",
		Delay = 0.05,
	})
	local promiseSession = L.New({ mock = promiseMock, retries = 0, cache = 60 })

	local goodPromise = promiseSession:GetPromise("https://studio.test/promise")
	check(
		waitUntil(function()
			return #promiseMock:Calls() >= 1
		end),
		"GetPromise starts before await"
	)
	local goodOk, goodRes = awaitPromise(goodPromise)
	eq(goodOk, true, "GetPromise resolves")
	eq(goodRes.Body, "promise body", "GetPromise resolved body")

	local badPromiseOk, badPromiseRes = awaitPromise(promiseSession:GetPromise("https://studio.test/promise-missing"))
	eq(badPromiseOk, false, "404 promise rejects")
	eq(badPromiseRes.Error, E.Errors.HttpStatus, "404 promise rejection response Error")
	eq(badPromiseRes.Status, 404, "404 promise rejection response Status")

	local invalidCallOk = pcall(function()
		return promiseSession:GetPromise("https://studio.test/promise", { timeout = 0 })
	end)
	check(invalidCallOk, "GetPromise bad options does not throw")
	local invalidOk, invalidRes =
		awaitPromise(promiseSession:GetPromise("https://studio.test/promise", { timeout = 0 }))
	eq(invalidOk, false, "bad options promise rejects")
	eq(invalidRes.Error, E.Errors.BadOptions, "bad options rejection Error BadOptions")
	eq(invalidRes.Attempts, 0, "bad options rejection attempts 0")

	local chainOk, chainValue = awaitPromise(goodPromise:andThen(function(value)
		return value.Body .. "!"
	end))
	eq(chainOk, true, "Promise andThen resolves")
	eq(chainValue, "promise body!", "Promise andThen transforms value")

	local catchOk, catchValue =
		awaitPromise(promiseSession:GetPromise("https://studio.test/promise-missing"):catch(function(value)
			return "caught:" .. tostring(value.Status)
		end))
	eq(catchOk, true, "Promise catch resolves")
	eq(catchValue, "caught:404", "Promise catch transforms failed response")

	local finallyRan = false
	local finallyOk, finallyRes = awaitPromise(goodPromise:finally(function()
		finallyRan = true
	end))
	eq(finallyOk, true, "Promise finally keeps success")
	eq(finallyRes.Body, "promise body", "Promise finally keeps response")
	eq(finallyRan, true, "Promise finally runs")

	local retryPromiseSession = L.New({ mock = promiseMock, retries = 1, retryWait = 0 })
	local retryPromiseOk, retryPromiseRes =
		awaitPromise(retryPromiseSession:GetPromise("https://studio.test/promise-retry"))
	eq(retryPromiseOk, true, "promise retry resolves")
	eq(retryPromiseRes.Attempts, 2, "promise retry attempts 2")

	local cancelResponses = 0
	local cancelConnection = promiseSession.OnResponse:Connect(function()
		cancelResponses += 1
	end)
	local cancelled = promiseSession:GetPromise("https://studio.test/promise-slow")
	check(
		waitUntil(function()
			return #promiseMock:Calls() >= 1
		end),
		"slow promise started"
	)
	cancelled:cancel()
	check(
		waitUntil(function()
			return cancelResponses >= 1
		end),
		"cancelled promise call still fires OnResponse"
	)
	cancelConnection:Disconnect()
	local afterCancel = promiseSession:Get("https://studio.test/promise-slow")
	eq(afterCancel.FromCache, true, "cancelled promise call still stores cache")
	eq(afterCancel.Attempts, 0, "cache after cancelled promise attempts 0")
	eq(afterCancel.Body, "slow promise", "cache after cancelled promise body")

	-- Top-level helpers reject bad URLs locally -------------------------------
	local topBad = L.Get("http://bad.test/top")
	eq(topBad.Error, E.Errors.BadURL, "top-level Get bad URL BadURL")
	eq(topBad.Attempts, 0, "top-level bad URL attempts 0")
	local topParallelBadList = pcall(function()
		return L.Parallel(5)
	end)
	check(not topParallelBadList, "top-level Parallel bad list throws")

	-- Optional live HTTPS check ------------------------------------------------
	local httpService = game:GetService("HttpService")
	if httpService.HttpEnabled then
		local liveOk, liveRes = pcall(function()
			return L.New({ timeout = 5, retries = 0 }):Get("https://example.com/")
		end)
		if liveOk and liveRes ~= nil and liveRes.OK then
			print(
				string.format(
					"[LewaHTTP][studio] real HTTPS: status=%s size=%d",
					tostring(liveRes.Status),
					liveRes.Size
				)
			)
		else
			local reason = if liveRes ~= nil
				then tostring(liveRes.Error) .. " " .. tostring(liveRes.ErrorText)
				else tostring(liveRes)
			print("[LewaHTTP][studio] real HTTPS skipped or failed without failing tests: " .. reason)
		end
	else
		print("[LewaHTTP][studio] real HTTPS SKIP: HttpService.HttpEnabled is false")
	end

	print(string.format("[LewaHTTP][studio] %d checks, %d passed, %d failed", checks, checks - failed, failed))
	return checks, failed, failures
end

return run
