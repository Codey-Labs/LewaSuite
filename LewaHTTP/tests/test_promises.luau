local Harness = require("./harness")
local L = Harness.LoadMain()
local E = L.Enums
local suite = Harness.suite("promises")

local function awaitPromise(promise)
	return Harness.await(function()
		return promise:await()
	end)
end

local replyMock = L.Mock()
replyMock:Reply(E.Methods.Get, "https://promise.test/good", { Status = 200, Body = "good" })
replyMock:Reply(E.Methods.Post, "https://promise.test/good", { Status = 200, Body = "posted" })
replyMock:Reply(E.Methods.Put, "https://promise.test/good", { Status = 200, Body = "put" })
replyMock:Reply(E.Methods.Patch, "https://promise.test/good", { Status = 200, Body = "patch" })
replyMock:Reply(E.Methods.Delete, "https://promise.test/good", { Status = 200, Body = "delete" })
replyMock:Reply(E.Methods.Head, "https://promise.test/good", { Status = 200, Body = "" })
replyMock:Reply(E.Methods.Options, "https://promise.test/good", { Status = 200, Body = "options" })
replyMock:Reply(E.Methods.Get, "https://promise.test/missing", { Status = 404, Body = "missing" })
local session = L.New({ mock = replyMock, retries = 0 })

-- Starts at once and resolves -------------------------------------------------
local goodPromise = session:GetPromise("https://promise.test/good")
local startedBeforeAwait = Harness.waitFor(function()
	return #replyMock:Calls() >= 1
end, 2)
suite:eq(startedBeforeAwait, true, "GetPromise starts before await")
local okGood, goodRes = awaitPromise(goodPromise)
suite:eq(okGood, true, "GetPromise resolves")
suite:eq(goodRes.OK, true, "resolved response OK")
suite:eq(goodRes.Body, "good", "resolved response body")
local againOk, againRes = goodPromise:await()
suite:eq(againOk, true, "settled await returns true immediately")
suite:eq(againRes, goodRes, "settled await returns same response")

-- All method promise forms ----------------------------------------------------
local methodPromises = {
	{
		"GetPromise",
		function()
			return session:GetPromise("https://promise.test/good")
		end,
		"good",
	},
	{
		"PostPromise",
		function()
			return session:PostPromise("https://promise.test/good")
		end,
		"posted",
	},
	{
		"PutPromise",
		function()
			return session:PutPromise("https://promise.test/good")
		end,
		"put",
	},
	{
		"PatchPromise",
		function()
			return session:PatchPromise("https://promise.test/good")
		end,
		"patch",
	},
	{
		"DeletePromise",
		function()
			return session:DeletePromise("https://promise.test/good")
		end,
		"delete",
	},
	{
		"HeadPromise",
		function()
			return session:HeadPromise("https://promise.test/good")
		end,
		"",
	},
	{
		"OptionsPromise",
		function()
			return session:OptionsPromise("https://promise.test/good")
		end,
		"options",
	},
	{
		"RequestPromise",
		function()
			return session:RequestPromise(E.Methods.Get, "https://promise.test/good")
		end,
		"good",
	},
}
for _, entry in ipairs(methodPromises) do
	local ok, res = awaitPromise(entry[2]())
	suite:eq(ok, true, entry[1] .. " resolves")
	suite:eq(res.Body, entry[3], entry[1] .. " body")
end

-- Rejects failed responses ----------------------------------------------------
local failPromise = session:GetPromise("https://promise.test/missing")
local failOk, failRes = awaitPromise(failPromise)
suite:eq(failOk, false, "404 promise rejects")
suite:eq(failRes.OK, false, "rejected response not OK")
suite:eq(failRes.Error, E.Errors.HttpStatus, "rejected response error enum")
suite:eq(failRes.Status, 404, "rejected response status")
suite:eq(failRes.Body, "missing", "rejected response body kept")

local networkMock = L.Mock()
networkMock:Fail(E.Methods.Get, "https://promise.test/network", E.Errors.Timeout, "slow server")
local networkSession = L.New({ mock = networkMock, retries = 0 })
local netOk, netRes = awaitPromise(networkSession:GetPromise("https://promise.test/network"))
suite:eq(netOk, false, "network failure rejects")
suite:eq(netRes.Error, E.Errors.Timeout, "network rejection error enum")
suite:eq(netRes.ErrorText, "slow server", "network rejection error text")

-- Chaining, catch, finally ----------------------------------------------------
local chainOk, chainValue = awaitPromise(goodPromise
	:andThen(function(res)
		return res.Body .. "!"
	end)
	:andThen(function(text)
		return text .. "?"
	end))
suite:eq(chainOk, true, "andThen chain resolves")
suite:eq(chainValue, "good!?", "andThen chain transforms value")

local chainPromiseOk, chainPromiseValue = awaitPromise(goodPromise
	:andThen(function()
		return session:GetPromise("https://promise.test/good")
	end)
	:andThen(function(res)
		return res.Status
	end))
suite:eq(chainPromiseOk, true, "andThen returning promise resolves")
suite:eq(chainPromiseValue, 200, "andThen returning promise value")

local catchOk, catchValue = awaitPromise(failPromise:catch(function(res)
	return "caught:" .. tostring(res.Status)
end))
suite:eq(catchOk, true, "catch handles rejection")
suite:eq(catchValue, "caught:404", "catch transforms failed response")
local catchRecoverOk, catchRecoverRes = awaitPromise(failPromise:catch(function()
	return session:GetPromise("https://promise.test/good")
end))
suite:eq(catchRecoverOk, true, "catch can return a promise")
suite:eq(catchRecoverRes.Body, "good", "catch recovery response")

local finallyRan = false
local finallyGoodOk, finallyGoodRes = awaitPromise(goodPromise:finally(function()
	finallyRan = true
end))
suite:eq(finallyGoodOk, true, "finally keeps success")
suite:eq(finallyGoodRes.Body, "good", "finally keeps response")
suite:eq(finallyRan, true, "finally runs on success")

local finallyFailRan = false
local finallyFailOk, finallyFailRes = awaitPromise(failPromise:finally(function()
	finallyFailRan = true
end))
suite:eq(finallyFailOk, false, "finally keeps rejection")
suite:eq(finallyFailRes.Error, E.Errors.HttpStatus, "finally keeps failed response")
suite:eq(finallyFailRan, true, "finally runs on rejection")

-- Bad options reject with a failed response ----------------------------------
local badPromiseCallOk = pcall(function()
	return session:GetPromise("https://promise.test/good", { timeout = 0 })
end)
suite:eq(badPromiseCallOk, true, "GetPromise with bad options does not throw")
local badOk, badRes = awaitPromise(session:GetPromise("https://promise.test/good", { timeout = 0 }))
suite:eq(badOk, false, "bad options promise rejects")
suite:eq(badRes.Error, E.Errors.BadOptions, "bad options rejection error")
suite:eq(badRes.Attempts, 0, "bad options rejection attempts 0")
local badUrlOk, badUrlRes = awaitPromise(session:GetPromise("http://bad.test/x"))
suite:eq(badUrlOk, false, "bad URL promise rejects")
suite:eq(badUrlRes.Error, E.Errors.BadURL, "bad URL rejection error")

-- Cancellation does not stop call, signals, cache, or shared waiter -----------
local cancelMock = L.Mock()
cancelMock:Reply(E.Methods.Get, "https://promise.test/cancel", {
	Status = 200,
	Body = "cancel body",
	Delay = 0.05,
})
local cancelSession = L.New({ mock = cancelMock, cache = 60, retries = 0 })
local cancelResponses = 0
cancelSession.OnResponse:Connect(function()
	cancelResponses += 1
end)
local cancelDone = 0
local cancelResults = {}
local cancelledPromise = cancelSession:GetPromise("https://promise.test/cancel")
Harness.await(function()
	Harness.waitFor(function()
		return #cancelMock:Calls() >= 1
	end, 2)
	cancelledPromise:cancel()
	suite:eq(cancelledPromise:awaitStatus(), "Cancelled", "cancel changes promise status")
	Harness.task.spawn(function()
		cancelResults[1] = cancelSession:Get("https://promise.test/cancel")
		cancelDone += 1
	end)
	Harness.waitFor(function()
		return cancelDone == 1
	end, 2)
end)
local cancelWaitOk, cancelWaitValue = cancelledPromise:await()
suite:eq(cancelWaitOk, false, "cancelled promise await returns false")
suite:eq(cancelWaitValue, nil, "cancelled promise await has nil value")
suite:eq(cancelDone, 1, "shared waiter wakes after cancel")
suite:eq(cancelResults[1].OK, true, "shared waiter gets OK response")
suite:eq(cancelResults[1].FromCache, true, "shared waiter marked from cache")
suite:eq(cancelResults[1].Attempts, 0, "shared waiter attempts 0")
suite:eq(cancelResults[1].Body, "cancel body", "shared waiter body")
local cancelSignalsOk = Harness.waitFor(function()
	return cancelResponses >= 2
end, 2)
suite:eq(cancelSignalsOk, true, "signals fire for cancelled call and shared waiter")
local afterCancel = cancelSession:Get("https://promise.test/cancel")
suite:eq(afterCancel.FromCache, true, "cancelled call still stores cache")
suite:eq(afterCancel.Attempts, 0, "cache hit after cancelled call attempts 0")
suite:eq(afterCancel.Body, "cancel body", "cache body after cancelled call")
suite:eq(#cancelMock:Calls(), 1, "cancelled call sends one request")

-- Promise calls use retries, signals, cookies, limiter, cache -----------------
local featureMock = L.Mock()
local featureAttempt = 0
featureMock:Reply(E.Methods.Get, "https://promise.test/feature", function()
	featureAttempt += 1
	if featureAttempt == 1 then
		return { Status = 500, Body = "fail" }
	end
	return { Status = 200, Body = "ok" }
end)
featureMock:Reply(E.Methods.Post, "https://promise.test/login", {
	Status = 200,
	Headers = { ["Set-Cookie"] = "psid=1; Path=/" },
	Body = "in",
})
featureMock:Reply(E.Methods.Get, "https://promise.test/profile", function(request)
	return { Status = 200, Body = tostring(request.Headers.Cookie) }
end)
local limiter = L.Limiter(6000, 1)
local featureSession = L.New({
	mock = featureMock,
	retries = 1,
	retryWait = 0,
	cache = 60,
	limiter = limiter,
})
local featureRequests = 0
local featureRetries = 0
local featureResponses = 0
featureSession.OnRequest:Connect(function()
	featureRequests += 1
end)
featureSession.OnRetry:Connect(function()
	featureRetries += 1
end)
featureSession.OnResponse:Connect(function()
	featureResponses += 1
end)
local featureOk, featureRes = awaitPromise(featureSession:GetPromise("https://promise.test/feature"))
suite:eq(featureOk, true, "promise retry resolves")
suite:eq(featureRes.Attempts, 2, "promise retry attempts 2")
local featureSignalsOk = Harness.waitFor(function()
	return featureRequests == 2 and featureRetries == 1 and featureResponses == 1
end, 2)
suite:eq(featureSignalsOk, true, "promise retry signals apply")
local featureCachedOk, featureCachedRes = awaitPromise(featureSession:GetPromise("https://promise.test/feature"))
suite:eq(featureCachedOk, true, "promise repeat resolves")
suite:eq(featureCachedRes.FromCache, true, "promise repeat uses cache")
suite:eq(featureCachedRes.Attempts, 0, "promise cache hit attempts 0")
local loginOk, loginRes = awaitPromise(featureSession:PostPromise("https://promise.test/login"))
suite:eq(loginOk, true, "promise POST login ok")
suite:eq(loginRes.OK, true, "promise login response OK")
local profileOk, profileRes = awaitPromise(featureSession:GetPromise("https://promise.test/profile"))
suite:eq(profileOk, true, "promise cookie GET ok")
suite:eq(profileRes.Body, "psid=1", "promise calls capture and send cookies")

local limiterMock = L.Mock()
limiterMock:Reply(E.Methods.Get, "*", { Status = 200, Body = "limit" })
local waitLimiter = L.Limiter(6000, 1)
local limiterSession = L.New({ mock = limiterMock, retries = 0, limiter = waitLimiter })
local limitOk1 = awaitPromise(limiterSession:GetPromise("https://promise.test/good"))
local limitOk2 = awaitPromise(limiterSession:GetPromise("https://promise.test/good"))
suite:eq(limitOk1, true, "limiter promise 1 resolves")
suite:eq(limitOk2, true, "limiter promise 2 resolves")
suite:eq(limiterSession:Stats().LimitWaits, 1, "promise calls wait on limiter")

-- Top-level promise helpers use the default session ---------------------------
Harness.HttpService.nextReply = {
	StatusCode = 200,
	StatusMessage = "OK",
	Headers = {},
	Body = "top promise",
}
local topOk, topRes = awaitPromise(L.GetPromise("https://promise.test/top"))
Harness.HttpService.nextReply = nil
suite:eq(topOk, true, "top-level GetPromise resolves")
suite:eq(topRes.Body, "top promise", "top-level GetPromise body")

assert(suite:report())
