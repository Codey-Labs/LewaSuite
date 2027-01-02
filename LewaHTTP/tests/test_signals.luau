local Harness = require("./harness")
local L = Harness.LoadMain()
local E = L.Enums
local suite = Harness.suite("signals")

local function waitFor(predicate, label)
	local ok = Harness.waitFor(predicate, 2)
	suite:check(ok, label or "signal wait")
	return ok
end

-- Retried success: OnRequest twice, OnRetry once, OnResponse once ------------
local retryMock = L.Mock()
local retryAttempt = 0
retryMock:Reply(E.Methods.Get, "https://sig.test/retry", function()
	retryAttempt += 1
	if retryAttempt == 1 then
		return { Status = 500, StatusText = "Server Error", Body = "first", Headers = {} }
	end
	return { Status = 200, StatusText = "OK", Body = "second", Headers = { ["X-Reply"] = "yes" } }
end)
local retrySession = L.New({ mock = retryMock, retries = 1, retryWait = 0 })
local requests, retries, responses, errors = {}, {}, {}, {}
local connections = {
	retrySession.OnRequest:Connect(function(info)
		requests[#requests + 1] = info
	end),
	retrySession.OnRetry:Connect(function(info)
		retries[#retries + 1] = info
	end),
	retrySession.OnResponse:Connect(function(res)
		responses[#responses + 1] = res
	end),
	retrySession.OnError:Connect(function(res)
		errors[#errors + 1] = res
	end),
}
local retryRes = retrySession:Get("https://sig.test/retry")
suite:eq(retryRes.OK, true, "signal retry call succeeds")
waitFor(function()
	return #requests == 2 and #retries == 1 and #responses == 1
end, "retry signals fired")
Harness.task.wait(0.02)
suite:eq(#errors, 0, "successful retry fires no OnError")
suite:eq(#requests, 2, "OnRequest fires once per try")
suite:eq(requests[1].Attempt, 1, "OnRequest attempt 1")
suite:eq(requests[2].Attempt, 2, "OnRequest attempt 2")
suite:eq(requests[1].Method, E.Methods.Get, "OnRequest method")
suite:eq(requests[1].URL, "https://sig.test/retry", "OnRequest URL")
suite:check(requests[1] ~= requests[2], "OnRequest info tables are fresh")
local requestKeyCount = 0
for _ in pairs(requests[1]) do
	requestKeyCount += 1
end
suite:eq(requestKeyCount, 3, "OnRequest info has only Method URL Attempt")
suite:eq(rawget(requests[1], "Headers"), nil, "OnRequest has no Headers key")
suite:eq(rawget(requests[1], "headers"), nil, "OnRequest has no headers key")
suite:eq(#retries, 1, "OnRetry fires once")
local retryInfo = retries[1]
suite:eq(retryInfo.Method, E.Methods.Get, "OnRetry method")
suite:eq(retryInfo.URL, "https://sig.test/retry", "OnRetry URL")
suite:eq(retryInfo.Attempt, 2, "OnRetry attempt is retry number")
suite:eq(retryInfo.Reason, E.RetryReasons.ServerError, "OnRetry reason")
suite:eq(retryInfo.Status, 500, "OnRetry status")
suite:check(type(retryInfo.Delay) == "number" and retryInfo.Delay >= 0, "OnRetry delay")
local retryKeyCount = 0
for _ in pairs(retryInfo) do
	retryKeyCount += 1
end
suite:eq(retryKeyCount, 6, "OnRetry info has six fields")
suite:eq(#responses, 1, "OnResponse fires once for call")
local responsePayload = responses[1]
suite:check(responsePayload ~= retryRes, "OnResponse payload is a copy")
suite:eq(responsePayload.OK, true, "OnResponse payload OK")
suite:eq(responsePayload.Attempts, 2, "OnResponse payload Attempts")
suite:eq(responsePayload.FromCache, false, "OnResponse payload FromCache")
suite:eq(responsePayload:Header("x-reply"), "yes", "OnResponse payload has Header method")
responsePayload.Headers["X-Mut"] = "1"
responsePayload.Data = { mutated = true }
suite:eq(retryRes.Headers["X-Mut"], nil, "payload header mutation does not harm caller")
suite:eq(retryRes.Data, nil, "payload Data mutation does not harm caller")
suite:eq(retryRes:Header("x-reply"), "yes", "caller response headers intact")
for _, connection in ipairs(connections) do
	connection:Disconnect()
end

-- Failure: OnResponse then OnError -------------------------------------------
local failMock = L.Mock()
failMock:Reply(E.Methods.Get, "https://sig.test/fail", { Status = 404, Body = "missing" })
local failSession = L.New({ mock = failMock, retries = 0 })
local failOrder = {}
local failResponses, failErrors = {}, {}
failSession.OnResponse:Connect(function(res)
	failOrder[#failOrder + 1] = "response"
	failResponses[#failResponses + 1] = res
end)
failSession.OnError:Connect(function(res)
	failOrder[#failOrder + 1] = "error"
	failErrors[#failErrors + 1] = res
end)
local failRes = failSession:Get("https://sig.test/fail")
waitFor(function()
	return #failOrder == 2
end, "failure signals fired")
suite:eq(failOrder[1], "response", "OnResponse fires before OnError")
suite:eq(failOrder[2], "error", "OnError fires after OnResponse")
suite:eq(#failResponses, 1, "one OnResponse on failure")
suite:eq(#failErrors, 1, "one OnError on failure")
suite:eq(failResponses[1].OK, false, "failure OnResponse OK false")
suite:eq(failResponses[1].Error, E.Errors.HttpStatus, "failure OnResponse error enum")
suite:eq(failResponses[1].Status, 404, "failure OnResponse status")
suite:eq(failErrors[1].Error, E.Errors.HttpStatus, "failure OnError error enum")
suite:eq(failErrors[1].Status, 404, "failure OnError status")
suite:check(failResponses[1] ~= failRes and failErrors[1] ~= failRes, "failure payload copies")
suite:check(failResponses[1] ~= failErrors[1], "OnResponse and OnError get separate copies")

-- Bad input: OnResponse and OnError, no OnRequest -----------------------------
local badSession = L.New({ mock = L.Mock(), retries = 0 })
local badRequests, badResponses, badErrors = {}, {}, {}
badSession.OnRequest:Connect(function(info)
	badRequests[#badRequests + 1] = info
end)
badSession.OnResponse:Connect(function(res)
	badResponses[#badResponses + 1] = res
end)
badSession.OnError:Connect(function(res)
	badErrors[#badErrors + 1] = res
end)
local badRes = badSession:Get("http://bad.test/x")
waitFor(function()
	return #badResponses == 1 and #badErrors == 1
end, "bad input signals fired")
Harness.task.wait(0.02)
suite:eq(#badRequests, 0, "bad input fires no OnRequest")
suite:eq(badResponses[1].Error, E.Errors.BadURL, "bad input OnResponse error")
suite:eq(badResponses[1].Attempts, 0, "bad input OnResponse Attempts 0")
suite:eq(badErrors[1].Error, E.Errors.BadURL, "bad input OnError error")
suite:eq(badRes.Error, E.Errors.BadURL, "bad input response error")

-- Cache hit fires OnResponse only --------------------------------------------
local cacheMock = L.Mock()
cacheMock:Reply(E.Methods.Get, "https://sig.test/cache", { Status = 200, Body = "cached" })
local cacheSession = L.New({ mock = cacheMock, cache = 60, retries = 0 })
local cacheRequests, cacheResponses, cacheErrors = {}, {}, {}
cacheSession.OnRequest:Connect(function(info)
	cacheRequests[#cacheRequests + 1] = info
end)
cacheSession.OnResponse:Connect(function(res)
	cacheResponses[#cacheResponses + 1] = res
end)
cacheSession.OnError:Connect(function(res)
	cacheErrors[#cacheErrors + 1] = res
end)
cacheSession:Get("https://sig.test/cache")
local cacheHit = cacheSession:Get("https://sig.test/cache")
waitFor(function()
	return #cacheResponses == 2
end, "cache signals fired")
Harness.task.wait(0.02)
suite:eq(cacheHit.FromCache, true, "cache hit test uses cache")
suite:eq(#cacheRequests, 1, "cache hit fires no OnRequest")
suite:eq(#cacheResponses, 2, "cache hit fires OnResponse")
suite:eq(#cacheErrors, 0, "cache hit fires no OnError")
local cachedPayloads = 0
for _, payload in ipairs(cacheResponses) do
	if payload.FromCache and payload.Attempts == 0 then
		cachedPayloads += 1
	end
end
suite:eq(cachedPayloads, 1, "cache hit payload has FromCache and Attempts 0")

-- Shared in-flight reply fires OnResponse only -------------------------------
local sharedMock = L.Mock()
sharedMock:Reply(E.Methods.Get, "https://sig.test/shared", { Status = 200, Body = "shared", Delay = 0.04 })
local sharedSession = L.New({ mock = sharedMock, cache = 60, retries = 0 })
local sharedRequests, sharedResponses, sharedErrors = {}, {}, {}
sharedSession.OnRequest:Connect(function(info)
	sharedRequests[#sharedRequests + 1] = info
end)
sharedSession.OnResponse:Connect(function(res)
	sharedResponses[#sharedResponses + 1] = res
end)
sharedSession.OnError:Connect(function(res)
	sharedErrors[#sharedErrors + 1] = res
end)
local sharedDone = 0
Harness.await(function()
	Harness.task.spawn(function()
		sharedSession:Get("https://sig.test/shared")
		sharedDone += 1
	end)
	Harness.waitFor(function()
		return #sharedMock:Calls() >= 1
	end, 2)
	Harness.task.spawn(function()
		sharedSession:Get("https://sig.test/shared")
		sharedDone += 1
	end)
	Harness.waitFor(function()
		return sharedDone == 2
	end, 2)
end)
waitFor(function()
	return #sharedResponses == 2
end, "shared signals fired")
Harness.task.wait(0.02)
suite:eq(#sharedRequests, 1, "shared reply fires one OnRequest")
suite:eq(#sharedResponses, 2, "shared reply fires OnResponse per caller")
suite:eq(#sharedErrors, 0, "shared reply fires no OnError")
local sharedCached = 0
for _, payload in ipairs(sharedResponses) do
	if payload.FromCache and payload.Attempts == 0 then
		sharedCached += 1
	end
end
suite:eq(sharedCached, 1, "shared reply payload has FromCache and Attempts 0")
suite:eq(sharedSession:Stats().Shared, 1, "shared stats count")

-- Once, Disconnect, Wait ------------------------------------------------------
local hookMock = L.Mock()
hookMock:Reply(E.Methods.Get, "*", { Status = 200, Body = "hook" })
local hookSession = L.New({ mock = hookMock, retries = 0 })
local onceCount = 0
hookSession.OnRequest:Once(function()
	onceCount += 1
end)
hookSession:Get("https://sig.test/once")
hookSession:Get("https://sig.test/once")
waitFor(function()
	return onceCount >= 1
end, "Once listener fired")
Harness.task.wait(0.02)
suite:eq(onceCount, 1, "Once listener fires once")

local disconnectedCount = 0
local disconnectedConnection = hookSession.OnRequest:Connect(function()
	disconnectedCount += 1
end)
disconnectedConnection:Disconnect()
hookSession:Get("https://sig.test/disconnect")
Harness.task.wait(0.03)
suite:eq(disconnectedCount, 0, "Disconnect stops listener")

local waitedInfo = nil
Harness.task.spawn(function()
	waitedInfo = hookSession.OnRequest:Wait()
end)
Harness.task.wait(0.01)
hookSession:Get("https://sig.test/wait")
waitFor(function()
	return waitedInfo ~= nil
end, "Wait received payload")
suite:eq(waitedInfo.Attempt, 1, "Wait payload attempt")
suite:eq(waitedInfo.URL, "https://sig.test/wait", "Wait payload URL")
suite:eq(waitedInfo.Method, E.Methods.Get, "Wait payload method")

-- Slow listener does not delay the call --------------------------------------
local slowMock = L.Mock()
slowMock:Reply(E.Methods.Get, "https://sig.test/slow", { Status = 200, Body = "fast" })
local slowSession = L.New({ mock = slowMock, retries = 0 })
local slowStarted = false
local slowFinished = false
slowSession.OnResponse:Connect(function()
	slowStarted = true
	Harness.task.wait(0.08)
	slowFinished = true
end)
local slowT0 = os.clock()
local slowRes = slowSession:Get("https://sig.test/slow")
local slowElapsed = os.clock() - slowT0
suite:eq(slowRes.OK, true, "slow listener call succeeds")
suite:check(slowElapsed < 0.05, "slow listener does not delay call return")
waitFor(function()
	return slowStarted
end, "slow listener started")
waitFor(function()
	return slowFinished
end, "slow listener finished")

-- Throwing listener does not fail the call -----------------------------------
local throwMock = L.Mock()
throwMock:Reply(E.Methods.Get, "https://sig.test/throw", { Status = 200, Body = "safe" })
local throwSession = L.New({ mock = throwMock, retries = 0 })
local afterThrowCount = 0
throwSession.OnResponse:Connect(function()
	error("listener failure")
end)
throwSession.OnResponse:Connect(function()
	afterThrowCount += 1
end)
local throwRes = throwSession:Get("https://sig.test/throw")
suite:eq(throwRes.OK, true, "throwing listener does not fail call")
suite:eq(throwRes.Body, "safe", "throwing listener keeps response")
waitFor(function()
	return afterThrowCount == 1
end, "listeners after throwing listener still fire")

assert(suite:report())
