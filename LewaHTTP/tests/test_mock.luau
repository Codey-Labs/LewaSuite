local Harness = require("./harness")
local L = Harness.LoadMain()
local E = L.Enums
local suite = Harness.suite("mock")

local mock = L.Mock()
mock:Reply(E.Methods.Get, "https://x.com/a", { Status = 201, StatusText = "Created", Body = "one" })
mock:Reply(E.Methods.Get, "https://x.com/*", { Body = "wild" })
local function makeRequest(overrides)
	local request = {
		Method = E.Methods.Get,
		URL = "https://x.com/a",
		Headers = { ["X-Test"] = "1" },
		Body = "",
		Timeout = nil,
		Compress = E.Compression.None,
	}
	if overrides ~= nil then
		for key, value in pairs(overrides) do
			request[key] = value
		end
	end
	return request
end
local request = makeRequest()
local reply = mock:Send(request)
suite:eq(reply.OK, true, "exact reply ok")
suite:eq(reply.Status, 201, "exact status")
suite:eq(reply.StatusText, "Created", "exact status text")
suite:eq(reply.Body, "one", "exact body")
suite:eq(mock:Send(makeRequest({ URL = "https://x.com/b" })).Body, "wild", "wildcard reply")
suite:eq(
	mock:Send(makeRequest({ URL = "https://x.com/b", Method = E.Methods.Post })).Error,
	E.Errors.Network,
	"wrong method misses"
)
suite:check(
	mock:Send(makeRequest({ URL = "https://y.com/a" })).ErrorText
		:find("Mock: no reply for GET https://y.com/a", 1, true) ~= nil,
	"no reply message"
)

mock:Reply(E.Methods.Get, "https://x.com/a", { Status = 202, Body = "replaced" })
suite:eq(#mock:Calls(), 4, "four calls logged")
suite:eq(mock:Send(request).Body, "replaced", "same pattern replaces")
suite:eq(#mock:Calls(), 5, "replace does not add registration")

mock:Reply(E.Methods.Get, "https://fn.com/x", function(req)
	local original = req.URL
	req.URL = "mutated"
	return { Status = 200, Body = original .. "|" .. req.URL }
end)
local fnReply = mock:Send(makeRequest({ URL = "https://fn.com/x" }))
suite:eq(fnReply.Body, "https://fn.com/x|mutated", "function reply gets copy")
suite:eq(mock:Calls()[#mock:Calls()].URL, "https://fn.com/x", "function cannot mutate call log")

mock:Fail(E.Methods.Post, "https://x.com/fail")
local failReply = mock:Send(makeRequest({ Method = E.Methods.Post, URL = "https://x.com/fail" }))
suite:eq(failReply.OK, false, "Fail returns failure")
suite:eq(failReply.Error, E.Errors.Network, "Fail default network")
mock:Fail(E.Methods.Post, "https://x.com/timeout", E.Errors.Timeout, "slow")
local timeoutReply = mock:Send(makeRequest({ Method = E.Methods.Post, URL = "https://x.com/timeout" }))
suite:eq(timeoutReply.Error, E.Errors.Timeout, "Fail custom error")
suite:eq(timeoutReply.ErrorText, "slow", "Fail custom text")

local calls = mock:Calls()
calls[1].URL = "changed"
suite:eq(mock:Calls()[1].URL, "https://x.com/a", "Calls returns copies")
suite:eq(mock:Calls()[1].Headers["X-Test"], "1", "call headers logged")
mock:Clear()
suite:eq(#mock:Calls(), 0, "Clear empties calls")
suite:eq(mock:Send(request).Error, E.Errors.Network, "Clear empties replies")

local defaults = L.Mock()
defaults:Reply(E.Methods.Get, "*", {})
local defaultReply = defaults:Send(request)
suite:eq(defaultReply.OK, true, "default reply ok")
suite:eq(defaultReply.Status, 200, "default status 200")
suite:eq(defaultReply.StatusText, "", "default status text")
suite:eq(defaultReply.Body, "", "default body")
suite:eq(next(defaultReply.Headers), nil, "default headers empty")

local order = L.Mock()
order:Reply(E.Methods.Get, "https://x.com/a*", { Body = "first" })
order:Reply(E.Methods.Get, "https://x.com/a", { Body = "second" })
suite:eq(order:Send(request).Body, "first", "patterns checked in order")

suite:throws(function()
	order:Reply("GET", "https://x.com", {})
end, "bad method throws")
suite:throws(function()
	order:Reply(E.Methods.Get, "", {})
end, "empty pattern throws")
suite:throws(function()
	order:Reply(E.Methods.Get, "https://x.com", "bad")
end, "bad reply type throws")
suite:throws(function()
	order:Reply(E.Methods.Get, "https://x.com", { Status = "200" })
end, "bad reply status throws")
suite:throws(function()
	order:Reply(E.Methods.Get, "https://x.com", { Error = "Network" })
end, "bad reply error throws")
suite:throws(function()
	order:Fail(E.Methods.Get, "https://x.com", "Network")
end, "Fail bad error throws")

assert(suite:report())
