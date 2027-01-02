local Harness = require("./harness")
local L = Harness.LoadMain()
local E = L.Enums
local suite = Harness.suite("session")

local function newMock()
	local mock = L.Mock()
	mock:Reply(E.Methods.Get, "*", { Status = 200, Body = "ok" })
	mock:Reply(E.Methods.Post, "*", { Status = 200, Body = "posted" })
	mock:Reply(E.Methods.Put, "*", { Status = 200, Body = "put" })
	mock:Reply(E.Methods.Patch, "*", { Status = 200, Body = "patched" })
	mock:Reply(E.Methods.Delete, "*", { Status = 200, Body = "deleted" })
	mock:Reply(E.Methods.Head, "*", { Status = 200, Body = "" })
	mock:Reply(E.Methods.Options, "*", { Status = 200, Body = "options" })
	return mock
end

local function lastCall(mock)
	local calls = mock:Calls()
	return calls[#calls]
end

suite:eq(type(L.Jar), "function", "Jar exported")
suite:eq(type(L.Limiter), "function", "Limiter exported")
suite:eq(type(L.New), "function", "New exported")
suite:check(table.isfrozen(L.Enums), "Enums frozen")

-- Config ---------------------------------------------------------------------
suite:check(L.New({}) ~= nil, "New with defaults builds a session")
local badConfigs = {
	{ "unknown field hooks", { hooks = {} }, "hooks" },
	{ "bad base http", { base = "http://x.com" }, "base" },
	{ "bad base query", { base = "https://x.com?a=1" }, "base" },
	{ "bad timeout low", { timeout = 0 }, "timeout" },
	{ "bad timeout high", { timeout = 31 }, "timeout" },
	{ "bad timeout fraction", { timeout = 1.5 }, "timeout" },
	{ "bad timeout type", { timeout = "5" }, "timeout" },
	{ "bad retries high", { retries = 11 }, "retries" },
	{ "bad retries negative", { retries = -1 }, "retries" },
	{ "bad retries fraction", { retries = 0.5 }, "retries" },
	{ "bad retryWait", { retryWait = -1 }, "retryWait" },
	{ "bad retryWait NaN", { retryWait = 0 / 0 }, "retryWait" },
	{ "bad cache", { cache = -1 }, "cache" },
	{ "bad cache NaN", { cache = 0 / 0 }, "cache" },
	{ "bad maxBytes", { maxBytes = -1 }, "maxBytes" },
	{ "bad maxBytes fraction", { maxBytes = 1.5 }, "maxBytes" },
	{ "bad compress", { compress = "Gzip" }, "compress" },
	{ "bad compress enum group", { compress = E.Methods.Get }, "compress" },
	{ "bad cookies", { cookies = {} }, "cookies" },
	{ "bad mock", { mock = {} }, "mock" },
	{ "bad limiter", { limiter = {} }, "limiter" },
	{ "bad auth", { auth = { Kind = E.AuthKinds.Bearer, Value = "Bearer x\r\n" } }, "auth" },
	{ "bad headers value", { headers = { ["X-Test"] = "a\r\nb" } }, "headers" },
	{ "bad headers locked", { headers = { Host = "x" } }, "headers" },
	{ "bad headers type", { headers = "x" }, "headers" },
}
for _, case in ipairs(badConfigs) do
	local ok, err = pcall(L.New, case[2])
	suite:eq(ok, false, case[1] .. " throws")
	if not ok then
		local lower = tostring(err):lower()
		suite:check(lower:find("lewahttp.new:", 1, true) ~= nil, case[1] .. " prefix")
		suite:check(lower:find(case[3]:lower(), 1, true) ~= nil, case[1] .. " names field")
	end
end
local okNonTable = pcall(L.New, 5)
suite:eq(okNonTable, false, "non-table config throws")

local copyMock = newMock()
local rawConfig = { headers = { ["X-Copy"] = "original" }, mock = copyMock, retries = 0 }
local copySession = L.New(rawConfig)
rawConfig.headers["X-Copy"] = "changed"
rawConfig.retries = 9
copySession:Get("https://api.example.com/copy")
suite:eq(lastCall(copyMock).Headers["X-Copy"], "original", "New copies headers")
suite:eq(#copyMock:Calls(), 1, "copied session still uses one call")

-- Bad call input -------------------------------------------------------------
local badMock = newMock()
local badSession = L.New({ mock = badMock, retries = 0 })
local badRequests = {
	{
		"bad method",
		function()
			return badSession:Request("GET", "https://x.com/a")
		end,
		E.Errors.BadOptions,
	},
	{
		"missing method",
		function()
			return badSession:Request(nil, "https://x.com/a")
		end,
		E.Errors.BadOptions,
	},
	{
		"bad url scheme",
		function()
			return badSession:Get("http://x.com/a")
		end,
		E.Errors.BadURL,
	},
	{
		"relative without base",
		function()
			return badSession:Get("/a")
		end,
		E.Errors.BadURL,
	},
	{
		"non-string url",
		function()
			return badSession:Get(5)
		end,
		E.Errors.BadURL,
	},
	{
		"non-table options",
		function()
			return badSession:Get("https://x.com/a", 5)
		end,
		E.Errors.BadOptions,
	},
	{
		"unknown option",
		function()
			return badSession:Get("https://x.com/a", { hooks = {} })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad query value",
		function()
			return badSession:Get("https://x.com/a", { query = { n = 0 / 0 } })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad query type",
		function()
			return badSession:Get("https://x.com/a", { query = 5 })
		end,
		E.Errors.BadOptions,
	},
	{
		"body and json",
		function()
			return badSession:Post("https://x.com/a", { body = "x", json = { a = 1 } })
		end,
		E.Errors.BadBody,
	},
	{
		"json and form",
		function()
			return badSession:Post("https://x.com/a", { json = { a = 1 }, form = { a = 1 } })
		end,
		E.Errors.BadBody,
	},
	{
		"GET body",
		function()
			return badSession:Get("https://x.com/a", { body = "" })
		end,
		E.Errors.BadBody,
	},
	{
		"HEAD json",
		function()
			return badSession:Head("https://x.com/a", { json = true })
		end,
		E.Errors.BadBody,
	},
	{
		"bad body type",
		function()
			return badSession:Post("https://x.com/a", { body = 5 })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad json encode",
		function()
			return badSession:Post("https://x.com/a", { json = { bad = 0 / 0 } })
		end,
		E.Errors.BadBody,
	},
	{
		"bad form encode",
		function()
			return badSession:Post("https://x.com/a", { form = { bad = 0 / 0 } })
		end,
		E.Errors.BadBody,
	},
	{
		"bad form type",
		function()
			return badSession:Post("https://x.com/a", { form = "a=1" })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad files type",
		function()
			return badSession:Post("https://x.com/a", { files = "bad" })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad file entry",
		function()
			return badSession:Post("https://x.com/a", { files = { { Field = "f", Name = "a.txt" } } })
		end,
		E.Errors.BadBody,
	},
	{
		"file CRLF",
		function()
			return badSession:Post("https://x.com/a", {
				files = { { Field = "f", Name = "a\nb.txt", Data = "x" } },
			})
		end,
		E.Errors.BadBody,
	},
	{
		"bad header CRLF",
		function()
			return badSession:Get("https://x.com/a", { headers = { ["X-Test"] = "a\r\nb" } })
		end,
		E.Errors.BadHeader,
	},
	{
		"bad header locked",
		function()
			return badSession:Get("https://x.com/a", { headers = { ["User-Agent"] = "x" } })
		end,
		E.Errors.BadHeader,
	},
	{
		"bad header type",
		function()
			return badSession:Get("https://x.com/a", { headers = "x" })
		end,
		E.Errors.BadHeader,
	},
	{
		"bad timeout option",
		function()
			return badSession:Get("https://x.com/a", { timeout = 0 })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad timeout fraction",
		function()
			return badSession:Get("https://x.com/a", { timeout = 2.5 })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad retries option",
		function()
			return badSession:Get("https://x.com/a", { retries = 11 })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad cache option",
		function()
			return badSession:Get("https://x.com/a", { cache = -1 })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad maxBytes option",
		function()
			return badSession:Get("https://x.com/a", { maxBytes = 1.5 })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad compress option",
		function()
			return badSession:Get("https://x.com/a", { compress = "Gzip" })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad retryUnsafe option",
		function()
			return badSession:Get("https://x.com/a", { retryUnsafe = "yes" })
		end,
		E.Errors.BadOptions,
	},
	{
		"bad auth option",
		function()
			return badSession:Get("https://x.com/a", { auth = { Kind = E.AuthKinds.Bearer, Value = "Bearer x\r\n" } })
		end,
		E.Errors.BadOptions,
	},
}
for _, case in ipairs(badRequests) do
	local res = case[2]()
	suite:eq(res.OK, false, case[1] .. " fails")
	suite:eq(res.Error, case[3], case[1] .. " error enum")
	suite:eq(res.Attempts, 0, case[1] .. " attempts 0")
	suite:eq(res.FromCache, false, case[1] .. " not from cache")
	suite:eq(res.Body, "", case[1] .. " empty body")
end
suite:eq(#badMock:Calls(), 0, "bad input sends no request")
local badStats = badSession:Stats()
suite:eq(badStats.Calls, #badRequests, "bad input counts calls")
suite:eq(badStats.Errors, #badRequests, "bad input counts errors")
suite:eq(badStats.Requests, 0, "bad input counts no requests")
suite:check(table.isfrozen(badStats), "Stats returns frozen copy")

-- URL join and query ---------------------------------------------------------
local joinMock = newMock()
local joinSession = L.New({ base = "https://api.example.com/v1/", mock = joinMock, retries = 0 })
local joinRes = joinSession:Get("/users", { query = { page = 2, tag = { "a", "b" } } })
suite:eq(joinRes.OK, true, "joined URL request ok")
suite:eq(
	lastCall(joinMock).URL,
	"https://api.example.com/v1/users?page=2&tag=a&tag=b",
	"base join and query reach transport"
)
suite:eq(joinRes.URL, "https://api.example.com/v1/users?page=2&tag=a&tag=b", "response URL is requested URL")
local fragmentRes = joinSession:Get("/users#section")
suite:eq(fragmentRes.OK, true, "fragment removed before request")
suite:eq(lastCall(joinMock).URL, "https://api.example.com/v1/users", "fragment absent in call URL")

-- Bodies ---------------------------------------------------------------------
local bodyMock = newMock()
local bodySession = L.New({ mock = bodyMock, retries = 0 })
local rawRes = bodySession:Post("https://x.com/raw", {
	body = "hello",
	headers = { ["Content-Type"] = "text/plain" },
})
suite:eq(rawRes.OK, true, "raw body ok")
suite:eq(lastCall(bodyMock).Body, "hello", "raw body sent")
suite:eq(lastCall(bodyMock).Headers["Content-Type"], "text/plain", "raw content type kept")
bodySession:Post("https://x.com/raw2", { body = "hello" })
suite:eq(lastCall(bodyMock).Headers["Content-Type"], nil, "raw body does not add content type")

local jsonRes = bodySession:Post("https://x.com/json", { json = { name = "Ada", n = 3 } })
suite:eq(jsonRes.OK, true, "json body ok")
suite:eq(lastCall(bodyMock).Headers["Content-Type"], "application/json", "json content type added")
suite:eq(lastCall(bodyMock).Body, '{"n":3,"name":"Ada"}', "json body encoded")
bodySession:Post("https://x.com/json2", {
	json = { a = 1 },
	headers = { ["Content-Type"] = "application/vnd.api+json" },
})
suite:eq(lastCall(bodyMock).Headers["Content-Type"], "application/vnd.api+json", "json keeps caller content type")
bodySession:Post("https://x.com/jsonfalse", { json = false })
suite:eq(lastCall(bodyMock).Body, "false", "json false is a body")
suite:eq(lastCall(bodyMock).Headers["Content-Type"], "application/json", "json false sets content type")

local formRes = bodySession:Post("https://x.com/form", { form = { a = "two words", flag = false } })
suite:eq(formRes.OK, true, "form body ok")
suite:eq(lastCall(bodyMock).Headers["Content-Type"], "application/x-www-form-urlencoded", "form content type added")
suite:eq(lastCall(bodyMock).Body, "a=two+words&flag=false", "form body encoded")
bodySession:Post("https://x.com/form2", {
	form = { a = 1 },
	headers = { ["Content-Type"] = "application/custom" },
})
suite:eq(lastCall(bodyMock).Headers["Content-Type"], "application/custom", "form keeps caller content type")

local filesRes = bodySession:Post("https://x.com/files", {
	files = {
		{ Field = "file", Name = "a.txt", ContentType = "text/plain", Data = "hello" },
		{ Field = "other", Name = "b.bin", Data = "abc" },
	},
})
suite:eq(filesRes.OK, true, "files body ok")
local filesContentType = lastCall(bodyMock).Headers["Content-Type"]
suite:check(
	type(filesContentType) == "string" and filesContentType:find("^multipart/form%-data; boundary=LewaHTTP%-") ~= nil,
	"multipart content type with boundary"
)
local boundary = filesContentType:match("boundary=(.*)$")
local filesBody = lastCall(bodyMock).Body
suite:check(filesBody:find("--" .. boundary .. "\r\n", 1, true) ~= nil, "multipart starts with boundary")
suite:check(
	filesBody:find('Content-Disposition: form-data; name="file"; filename="a.txt"', 1, true) ~= nil,
	"multipart disposition"
)
suite:check(filesBody:find("Content-Type: text/plain\r\n\r\nhello", 1, true) ~= nil, "multipart content type and data")
suite:check(
	filesBody:find('name="other"; filename="b.bin"\r\n\r\nabc', 1, true) ~= nil,
	"multipart second part without content type"
)
suite:check(filesBody:find("--" .. boundary .. "--", 1, true) ~= nil, "multipart closing boundary")

-- Auth precedence ------------------------------------------------------------
local authMock = newMock()
local bearer = L.Bearer("session")
local sessionWithAuth = L.New({
	mock = authMock,
	retries = 0,
	headers = { Authorization = "SessionHeader" },
	auth = bearer,
})
sessionWithAuth:Get("https://x.com/auth")
suite:eq(lastCall(authMock).Headers.Authorization, "Bearer session", "session auth beats session header")
sessionWithAuth:Get("https://x.com/auth", { headers = { Authorization = "Bearer callheader" } })
suite:eq(lastCall(authMock).Headers.Authorization, "Bearer callheader", "call header beats session auth")
sessionWithAuth:Get("https://x.com/auth", {
	auth = L.Basic("user", "pass"),
	headers = { Authorization = "Bearer callheader" },
})
suite:eq(lastCall(authMock).Headers.Authorization, "Basic dXNlcjpwYXNz", "call auth beats call header")
local headerOnlySession = L.New({ mock = authMock, retries = 0, headers = { Authorization = "HeaderOnly" } })
headerOnlySession:Get("https://x.com/auth")
suite:eq(lastCall(authMock).Headers.Authorization, "HeaderOnly", "session header used without session auth")
local noAuthSession = L.New({ mock = authMock, retries = 0 })
noAuthSession:Get("https://x.com/auth")
suite:eq(lastCall(authMock).Headers.Authorization, nil, "no auth adds no header")

-- Jar and cookies ------------------------------------------------------------
local jar = L.Jar()
local cookieMock = L.Mock()
cookieMock:Reply(E.Methods.Post, "https://api.example.com/login", {
	Status = 200,
	Headers = { ["Set-Cookie"] = "sid=abc; Path=/; Secure; HttpOnly" },
	Body = "logged in",
})
cookieMock:Reply(E.Methods.Get, "https://api.example.com/profile", { Status = 200, Body = "profile" })
cookieMock:Reply(E.Methods.Get, "https://api.example.com/foreign", {
	Status = 200,
	Headers = { ["Set-Cookie"] = "bad=1; Domain=other.com; Path=/" },
})
local cookieSession = L.New({ mock = cookieMock, cookies = jar, retries = 0 })
cookieSession:Post("https://api.example.com/login")
suite:eq(jar:Get("sid"), "abc", "Set-Cookie captured into jar")
suite:eq(jar:Count(), 1, "jar count")
cookieSession:Get("https://api.example.com/profile")
suite:eq(lastCall(cookieMock).Headers.Cookie, "sid=abc", "jar cookie sent automatically")
cookieSession:Get("https://api.example.com/profile", { headers = { Cookie = "manual=1" } })
suite:eq(lastCall(cookieMock).Headers.Cookie, "manual=1", "manual Cookie header wins")
cookieSession:Get("https://api.example.com/foreign")
suite:eq(jar:Count(), 1, "foreign domain cookie rejected")
suite:eq(jar:Set("bad host!", "a", "b"), false, "Jar Set bad host false")
suite:eq(jar:Set("api.example.com", "bad name", "b"), false, "Jar Set bad name false")
suite:eq(jar:Set("api.example.com", "a", "bad;value"), false, "Jar Set bad value false")
suite:eq(jar:Set("api.example.com", "a", "b\nc"), false, "Jar Set control value false")
suite:eq(jar:Set("API.Example.com", "manual", "1"), true, "Jar Set good")
suite:eq(jar:Get("manual"), "1", "Jar Get")
local allCookies = jar:All()
allCookies[1].Value = "mutated"
suite:check(jar:Get("sid") == "abc" or jar:Get("manual") ~= "mutated", "Jar All returns copies")
suite:eq(jar:Remove("manual"), true, "Jar Remove true")
suite:eq(jar:Remove("manual"), false, "Jar Remove missing false")
suite:eq(jar:Remove(5), false, "Jar Remove bad input false")
jar:Clear()
suite:eq(jar:Count(), 0, "Jar Clear")

local expiryJar = L.Jar()
local expiryMock = L.Mock()
expiryMock:Reply(E.Methods.Get, "https://api.example.com/expire", {
	Status = 200,
	Headers = { ["Set-Cookie"] = "temp=1; Max-Age=1; Path=/" },
})
L.New({ mock = expiryMock, cookies = expiryJar, retries = 0 }):Get("https://api.example.com/expire")
suite:eq(expiryJar:Count(), 1, "expiring cookie stored")
Harness.task.wait(1.05)
suite:eq(expiryJar:Count(), 0, "expired cookie removed by Count")
suite:eq(#expiryJar:All(), 0, "expired cookie removed by All")
suite:eq(expiryJar:Get("temp"), nil, "expired cookie Get nil")

local sharedJar = L.Jar()
local sharedJarMock = L.Mock()
sharedJarMock:Reply(E.Methods.Post, "https://api.example.com/login", {
	Status = 200,
	Headers = { ["Set-Cookie"] = "shared=1; Path=/" },
})
sharedJarMock:Reply(E.Methods.Get, "https://api.example.com/shared", function(request)
	return { Status = 200, Body = tostring(request.Headers.Cookie) }
end)
local jarSessionA = L.New({ mock = sharedJarMock, cookies = sharedJar, retries = 0 })
local jarSessionB = L.New({ mock = sharedJarMock, cookies = sharedJar, retries = 0 })
jarSessionA:Post("https://api.example.com/login")
local sharedJarRes = jarSessionB:Get("https://api.example.com/shared")
suite:eq(sharedJarRes.Body, "shared=1", "shared Jar sends cookies to another session")

-- Limits, compress, timeout, and stats --------------------------------------
local largeMock = L.Mock()
largeMock:Reply(E.Methods.Get, "https://x.com/large", {
	Status = 200,
	StatusText = "OK",
	Headers = { ["X-Keep"] = "1" },
	Body = "0123456789",
})
local largeSession = L.New({ mock = largeMock, retries = 0, maxBytes = 5 })
local largeRes = largeSession:Get("https://x.com/large")
suite:eq(largeRes.OK, false, "TooLarge not OK")
suite:eq(largeRes.Error, E.Errors.TooLarge, "TooLarge error")
suite:eq(largeRes.Status, 200, "TooLarge keeps status")
suite:eq(largeRes.StatusText, "OK", "TooLarge keeps status text")
suite:eq(largeRes.Headers["X-Keep"], "1", "TooLarge keeps headers")
suite:eq(largeRes.Body, "", "TooLarge drops body")
suite:eq(largeRes.Size, 10, "TooLarge keeps size")
suite:eq(largeRes.Attempts, 1, "TooLarge not retried")
suite:eq(largeRes.ErrorText, "Body is 10 bytes; limit is 5 bytes", "TooLarge error text")
suite:eq(#largeMock:Calls(), 1, "TooLarge sends one request")
local exactLimit = L.New({ mock = largeMock, retries = 0, maxBytes = 10 })
suite:eq(exactLimit:Get("https://x.com/large").OK, true, "body equal to maxBytes allowed")

local optionMock = newMock()
local optionSession = L.New({ mock = optionMock, retries = 0, timeout = 5, compress = E.Compression.Gzip })
optionSession:Get("https://x.com/options")
suite:eq(lastCall(optionMock).Timeout, 5, "session timeout reaches mock")
suite:eq(lastCall(optionMock).Compress, E.Compression.Gzip, "session compress reaches mock")
optionSession:Get("https://x.com/options", { timeout = 9, compress = E.Compression.None })
suite:eq(lastCall(optionMock).Timeout, 9, "per-call timeout reaches mock")
suite:eq(lastCall(optionMock).Compress, E.Compression.None, "per-call compress reaches mock")
local defaultOptionSession = L.New({ mock = optionMock, retries = 0 })
defaultOptionSession:Get("https://x.com/options")
suite:eq(lastCall(optionMock).Timeout, nil, "default timeout nil")
suite:eq(lastCall(optionMock).Compress, E.Compression.None, "default compress None")

local statMock = L.Mock()
statMock:Reply(E.Methods.Get, "https://x.com/stats", { Status = 200, Body = "hello" })
statMock:Reply(E.Methods.Post, "https://x.com/stats", { Status = 404, Body = "no" })
local statSession = L.New({ mock = statMock, retries = 0 })
statSession:Get("https://x.com/stats")
statSession:Post("https://x.com/stats", { body = "abc" })
local stats = statSession:Stats()
suite:eq(stats.Calls, 2, "stats Calls")
suite:eq(stats.Requests, 2, "stats Requests")
suite:eq(stats.BytesIn, 7, "stats BytesIn")
suite:eq(stats.BytesOut, 3, "stats BytesOut")
suite:eq(stats.Errors, 1, "stats Errors")
local statsAgain = statSession:Stats()
suite:check(statsAgain ~= stats, "Stats returns a new copy")
suite:check(table.isfrozen(stats), "Stats copy is frozen")
suite:eq(statSession:Stats().Calls, 2, "Stats remains unchanged")

-- Retries --------------------------------------------------------------------
local retryMock = L.Mock()
local retryCount = 0
retryMock:Reply(E.Methods.Get, "https://x.com/flaky", function()
	retryCount += 1
	if retryCount == 1 then
		return { Status = 500, Body = "first fail" }
	end
	return { Status = 200, Body = "recovered" }
end)
retryMock:Reply(E.Methods.Post, "https://x.com/flaky", function()
	return { Status = 500, Body = "no retry" }
end)
local retrySession = L.New({ mock = retryMock, retries = 2, retryWait = 0 })
local flakyRes = retrySession:Get("https://x.com/flaky")
suite:eq(flakyRes.OK, true, "GET retries 500 then succeeds")
suite:eq(flakyRes.Attempts, 2, "flaky attempts 2")
suite:eq(flakyRes.Body, "recovered", "flaky body")
local postRes = retrySession:Post("https://x.com/flaky")
suite:eq(postRes.OK, false, "POST 500 fails")
suite:eq(postRes.Error, E.Errors.HttpStatus, "POST 500 error HttpStatus")
suite:eq(postRes.Status, 500, "POST 500 status kept")
suite:eq(postRes.Body, "no retry", "POST 500 body kept")
suite:eq(postRes.Attempts, 1, "POST not retried without retryUnsafe")
local postUnsafe = retrySession:Post("https://x.com/flaky", { retryUnsafe = true })
suite:eq(postUnsafe.Attempts, 3, "POST retried with retryUnsafe")
local retryStats = retrySession:Stats()
suite:eq(retryStats.Retries, 3, "stats retries count")
suite:eq(retryStats.Requests, 6, "stats includes retry attempts")

local longWaitMock = L.Mock()
longWaitMock:Reply(E.Methods.Get, "https://x.com/long", {
	Status = 503,
	Headers = { ["Retry-After"] = "60" },
	Body = "busy",
})
local longWaitSession = L.New({ mock = longWaitMock, retries = 3, retryWait = 0 })
local longWaitRes = longWaitSession:Get("https://x.com/long")
suite:eq(longWaitRes.Error, E.Errors.HttpStatus, "Retry-After over 30 stops with failure")
suite:eq(longWaitRes.Attempts, 1, "Retry-After over 30 sends one try")
suite:eq(#longWaitMock:Calls(), 1, "Retry-After over 30 no retry call")
suite:eq(longWaitRes.Body, "busy", "503 body kept")

local rateMock = L.Mock()
local rateCount = 0
rateMock:Reply(E.Methods.Get, "https://x.com/rate", function()
	rateCount += 1
	if rateCount == 1 then
		return { Status = 429, Headers = { ["Retry-After"] = "0" }, Body = "slow down" }
	end
	return { Status = 200, Body = "ok" }
end)
local rateSession = L.New({ mock = rateMock, retries = 1, retryWait = 0 })
local rateRes = rateSession:Get("https://x.com/rate")
suite:eq(rateRes.OK, true, "429 retries with Retry-After 0")
suite:eq(rateRes.Attempts, 2, "429 attempts 2")

-- Shared limiter across sessions ---------------------------------------------
local sharedLimiter = L.Limiter(6000, 1)
local limiterMock = L.Mock()
limiterMock:Reply(E.Methods.Get, "*", { Status = 200, Body = "ok" })
local limiterSessionA = L.New({ mock = limiterMock, limiter = sharedLimiter, retries = 0 })
local limiterSessionB = L.New({ mock = limiterMock, limiter = sharedLimiter, retries = 0 })
limiterSessionA:Get("https://x.com/limit")
limiterSessionB:Get("https://x.com/limit")
suite:eq(limiterSessionA:Stats().LimitWaits, 0, "first session no limiter wait")
suite:eq(limiterSessionB:Stats().LimitWaits, 1, "second session waits on shared limiter")
suite:check(limiterSessionB:Stats().LimitWait > 0, "limit wait recorded")
suite:check(limiterSessionB:Stats().LimitWait >= 0, "limit wait number")

-- Parallel -------------------------------------------------------------------
local parallelMock = L.Mock()
parallelMock:Reply(E.Methods.Get, "https://x.com/slow", { Status = 200, Body = "slow", Delay = 0.02 })
parallelMock:Reply(E.Methods.Get, "https://x.com/fast", { Status = 200, Body = "fast" })
local parallelSession = L.New({ mock = parallelMock, retries = 0 })
suite:throws(function()
	return parallelSession:Parallel(5)
end, "Parallel bad list throws")
suite:throws(function()
	return parallelSession:Parallel({}, { limit = 0 })
end, "Parallel limit 0 throws")
suite:throws(function()
	return parallelSession:Parallel({}, { limit = 1.5 })
end, "Parallel fractional limit throws")
suite:throws(function()
	return parallelSession:Parallel({}, 5)
end, "Parallel bad options throws")
local parallelResults = Harness.await(function()
	return parallelSession:Parallel({
		{ method = E.Methods.Get, url = "https://x.com/slow" },
		{ method = E.Methods.Get, url = "https://x.com/fast" },
		"not a table",
		{ method = E.Methods.Get, url = "https://x.com/fast", extra = true },
		{ method = E.Methods.Get, url = "http://bad" },
	}, { limit = 2 })
end)
suite:eq(#parallelResults, 5, "Parallel keeps list length")
suite:eq(parallelResults[1].Body, "slow", "Parallel result order 1")
suite:eq(parallelResults[2].Body, "fast", "Parallel result order 2")
suite:eq(parallelResults[3].OK, false, "Parallel non-table item fails")
suite:eq(parallelResults[3].Error, E.Errors.BadOptions, "Parallel non-table item error")
suite:eq(parallelResults[4].Error, E.Errors.BadOptions, "Parallel unknown item field error")
suite:eq(parallelResults[5].Error, E.Errors.BadURL, "Parallel bad item URL error")

local Scheduler = Harness.loadFile("Support/Scheduler")
local maxActive = 0
local active = 0
local schedulerResults = Harness.await(function()
	return Scheduler.Map({ 1, 2, 3, 4 }, 2, function(value)
		active += 1
		if active > maxActive then
			maxActive = active
		end
		Harness.task.wait(0.02)
		active -= 1
		return value * 10
	end)
end)
suite:eq(#schedulerResults, 4, "Scheduler result count")
suite:eq(schedulerResults[1], 10, "Scheduler order 1")
suite:eq(schedulerResults[4], 40, "Scheduler order 4")
suite:check(maxActive <= 2, "Scheduler honors limit")

-- Transport and top-level helpers --------------------------------------------
local Transport = Harness.loadFile("Internal/Transport")
suite:eq(Transport.ClassifyErrorText("Http requests are not enabled"), E.Errors.HttpDisabled, "transport disabled")
suite:eq(Transport.ClassifyErrorText("Something is not enabled"), E.Errors.HttpDisabled, "transport not enabled")
suite:eq(Transport.ClassifyErrorText("HTTP request timed out"), E.Errors.Timeout, "transport timed out")
suite:eq(Transport.ClassifyErrorText("timeout"), E.Errors.Timeout, "transport timeout")
suite:eq(Transport.ClassifyErrorText("Number of requests exceeded limit"), E.Errors.RateLimited, "transport limit")
suite:eq(Transport.ClassifyErrorText("Too Many Requests"), E.Errors.RateLimited, "transport 429 text")
suite:eq(Transport.ClassifyErrorText("429"), E.Errors.RateLimited, "transport 429")
suite:eq(Transport.ClassifyErrorText("Something else"), E.Errors.Network, "transport network")

local topStep = 0
Harness.HttpService.nextReply = function(request)
	topStep += 1
	if topStep == 1 then
		return {
			StatusCode = 200,
			StatusMessage = "OK",
			Headers = { ["Set-Cookie"] = "top=1; Path=/" },
			Body = "one",
		}
	end
	return {
		StatusCode = 200,
		StatusMessage = "OK",
		Headers = {},
		Body = tostring(request.Headers.Cookie),
	}
end
local topOne = L.Get("https://example.com/top")
local topTwo = L.Get("https://example.com/top2")
Harness.HttpService.nextReply = nil
suite:eq(topOne.OK, true, "top-level Get works")
suite:eq(topOne.Body, "one", "top-level Get body")
suite:eq(topTwo.OK, true, "top-level Get shared session")
suite:eq(topTwo.Body, "top=1", "default session shares its cookie jar")

Harness.HttpService.nextReply = function()
	error("HTTP requests are not enabled")
end
local disabledRes = L.Get("https://example.com/disabled", { retries = 0 })
Harness.HttpService.nextReply = nil
suite:eq(disabledRes.Error, E.Errors.HttpDisabled, "top-level transport failure maps HttpDisabled")

suite:check(L.Delete ~= nil and L.Put ~= nil and L.Patch ~= nil, "top-level method helpers exist")
suite:check(L.GetPromise ~= nil and L.RequestPromise ~= nil, "top-level promise helpers exist")
suite:eq(type(L.Parallel), "function", "top-level Parallel exists")

assert(suite:report())
