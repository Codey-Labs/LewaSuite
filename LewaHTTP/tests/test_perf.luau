local Harness = require("./harness")
local process = require("@lune/process")
local L = Harness.LoadMain()
local E = L.Enums
local URL = Harness.loadFile("Internal/URL")
local Headers = Harness.loadFile("Internal/Headers")
local Base64 = Harness.loadFile("Internal/Base64")
local Cookies = Harness.loadFile("Internal/Cookies")
local Retry = Harness.loadFile("Internal/Retry")
local Response = Harness.loadFile("Internal/Response")

local function bench(label, iterations, fn)
	local start = os.clock()
	for i = 1, iterations do
		fn(i)
	end
	local elapsed = os.clock() - start
	local micros = elapsed / iterations * 1000000
	print(string.format("%-46s %9.3f us/op  (%d ops, %.4fs)", label, micros, iterations, elapsed))
	return micros
end

print(
	string.format(
		"LewaHTTP benchmarks | Lune 0.10.5 | %s %s | --!optimize 2",
		tostring(process.os),
		tostring(process.arch)
	)
)
print(string.format("%-46s %9s %10s", "Benchmark", "us/op", "iterations"))

local base = "https://api.example.com/v1"
local query = { page = 2, limit = 50, sort = "name", tag = "alpha", active = true, q = "two words" }

bench("URL join without query", 20000, function()
	local joined = URL.Join(base, "/users")
	if not joined.OK then
		error("join failed")
	end
end)
bench("URL join with six-key query", 20000, function()
	local joined = URL.Join(base, "/users")
	local ok, text = URL.BuildQuery(query)
	if not joined.OK or not ok then
		error("query failed")
	end
	local _ = joined.URL .. "?" .. text
end)

local defaults = Headers.Normalize({
	["Accept"] = "application/json",
	["Authorization"] = "Bearer token",
	["X-Client"] = "LewaHTTP",
	["X-One"] = "1",
	["X-Two"] = "2",
}).Entries
local extras = Headers.Normalize({ ["x-two"] = "override", ["X-Three"] = "3" }).Entries
bench("Header merge 5 defaults + 2 overrides", 20000, function()
	local merged = Headers.Merge(defaults, extras)
	if #merged ~= 6 then
		error("merge failed")
	end
end)

local keyEntries = Headers.Normalize({
	["Accept"] = "application/json",
	["Authorization"] = "Bearer token",
	["X-Client"] = "LewaHTTP",
	["X-One"] = "1",
	["X-Two"] = "2",
}).Entries
bench("Cache key for 5 headers", 20000, function()
	local ok = Headers.CacheKey(keyEntries)
	if not ok then
		error("cache key failed")
	end
end)

bench("Basic auth encode (32-byte password)", 20000, function()
	local auth = L.Basic("user", string.rep("p", 32))
	if auth.Kind ~= E.AuthKinds.Basic then
		error("auth failed")
	end
end)

local now = 1700000000
bench("Set-Cookie parse with 5 attributes", 20000, function()
	local parsed =
		Cookies.ParseSetCookie("sid=abc; Path=/app; Domain=example.com; HttpOnly; Secure", "api.example.com", "/x", now)
	if #parsed ~= 1 then
		error("cookie parse failed")
	end
end)

bench("Retry delay math", 20000, function()
	local delay = Retry.Delay(2, 1, 3, 0.5)
	if delay == nil then
		error("retry delay failed")
	end
end)

local limiter = L.Limiter(600000, 100000)
local limiterFailure = false
bench("Limiter TryTake", 50000, function()
	if not limiter:TryTake() then
		limiterFailure = true
	end
end)
if limiterFailure then
	error("limiter TryTake failed during benchmark")
end

local sample = Response.FromReply(
	"https://perf.test/x",
	200,
	"OK",
	{ ["Content-Type"] = "application/json", ["X-Test"] = "1" },
	'{"ok":true}',
	1,
	0.01,
	false
)
bench("Response copy", 50000, function()
	local copy = Response.Copy(sample, 0.01, true, 0)
	if not copy.OK then
		error("response copy failed")
	end
end)

local offMock = L.Mock()
offMock:Reply(E.Methods.Get, "https://perf.test/off", { Status = 200, Body = "ok" })
local offSession = L.New({ mock = offMock, retries = 0 })
local offFailures = 0
local offMicros = bench("Mock session GET, cache off (10k)", 10000, function()
	local res = offSession:Get("https://perf.test/off")
	if not res.OK or res.FromCache then
		offFailures += 1
	end
end)
if offFailures > 0 then
	error("cache off benchmark had unexpected responses")
end
if #offMock:Calls() ~= 10000 then
	error("cache off benchmark mock calls mismatch: " .. tostring(#offMock:Calls()))
end

local onMock = L.Mock()
onMock:Reply(E.Methods.Get, "https://perf.test/on", { Status = 200, Body = "ok" })
local onSession = L.New({ mock = onMock, cache = 3600, retries = 0 })
local onFailures = 0
local onMicros = bench("Mock session GET, cache on (10k)", 10000, function(i)
	local res = onSession:Get("https://perf.test/on")
	if not res.OK then
		onFailures += 1
	elseif i > 1 and (not res.FromCache or res.Attempts ~= 0) then
		onFailures += 1
	end
end)
if onFailures > 0 then
	error("cache on benchmark had unexpected responses")
end
if #onMock:Calls() ~= 1 then
	error("cache on benchmark mock calls mismatch: " .. tostring(#onMock:Calls()))
end

print(
	string.format(
		"Summary: cache off %.3f us/op, cache on %.3f us/op, ratio %.2fx",
		offMicros,
		onMicros,
		offMicros / onMicros
	)
)
