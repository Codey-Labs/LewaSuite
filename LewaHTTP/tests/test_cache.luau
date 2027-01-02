local Harness = require("./harness")
local L = Harness.LoadMain()
local E = L.Enums
local Cache = Harness.loadFile("Internal/Cache")
local suite = Harness.suite("cache")

-- Basic cache hit -------------------------------------------------------------
local basicMock = L.Mock()
basicMock:Reply(E.Methods.Get, "https://cache.test/a", {
	Status = 200,
	StatusText = "OK",
	Headers = { ["X-Reply"] = "yes" },
	Body = "alpha",
})
local basicSession = L.New({ mock = basicMock, cache = 60, retries = 0 })
local first = basicSession:Get("https://cache.test/a")
local second = basicSession:Get("https://cache.test/a")
suite:eq(first.OK, true, "first GET ok")
suite:eq(first.FromCache, false, "first GET not cached")
suite:eq(first.Attempts, 1, "first GET attempts 1")
suite:eq(second.OK, true, "second GET ok")
suite:eq(second.FromCache, true, "second GET from cache")
suite:eq(second.Attempts, 0, "second GET attempts 0")
suite:eq(second.Body, "alpha", "cached body kept")
suite:eq(second.Size, 5, "cached size kept")
suite:eq(second:Header("x-reply"), "yes", "cached header kept")
suite:eq(#basicMock:Calls(), 1, "one transport request for two GETs")
local basicStats = basicSession:Stats()
suite:eq(basicStats.CacheHits, 1, "stats CacheHits")
suite:eq(basicStats.Shared, 0, "stats Shared 0")
suite:eq(basicStats.Requests, 1, "stats Requests 1")
suite:eq(basicStats.Calls, 2, "stats Calls 2")
second.Headers["X-Mut"] = "1"
local third = basicSession:Get("https://cache.test/a")
suite:eq(third.Headers["X-Mut"], nil, "cached headers are copies")
suite:check(third ~= second and third ~= first, "cache responses are fresh tables")
suite:eq(third:Header("X-Reply"), "yes", "cache copy keeps header")

-- Fresh cached JSON decodes separately ---------------------------------------
local jsonMock = L.Mock()
jsonMock:Reply(E.Methods.Get, "https://cache.test/json", { Status = 200, Body = '{"a":1}' })
local jsonSession = L.New({ mock = jsonMock, cache = 60, retries = 0 })
local j1 = jsonSession:Get("https://cache.test/json")
local j1Data = j1:JSON()
local j2 = jsonSession:Get("https://cache.test/json")
suite:eq(j1.Data, j1Data, ":JSON caches on response")
suite:eq(j2.Data, nil, "cache copy starts with nil Data")
suite:eq(j2:JSON().a, 1, "cached body decodes JSON")
suite:eq(#jsonMock:Calls(), 1, "JSON cache sent one request")

-- Per-call cache override -----------------------------------------------------
local skipMock = L.Mock()
local skipCount = 0
skipMock:Reply(E.Methods.Get, "https://cache.test/skip", function()
	skipCount += 1
	return { Status = 200, Body = "body" .. tostring(skipCount) }
end)
local skipSession = L.New({ mock = skipMock, cache = 60, retries = 0 })
skipSession:Get("https://cache.test/skip")
local skipped = skipSession:Get("https://cache.test/skip", { cache = 0 })
suite:eq(skipped.FromCache, false, "cache=0 skips read")
suite:eq(skipped.Attempts, 1, "cache=0 sends request")
suite:eq(skipped.Body, "body2", "cache=0 response body")
suite:eq(#skipMock:Calls(), 2, "cache=0 sends second request")
local afterSkip = skipSession:Get("https://cache.test/skip")
suite:eq(afterSkip.FromCache, true, "cache=0 did not overwrite stored entry")
suite:eq(afterSkip.Body, "body1", "stored entry preserved after cache=0")
suite:eq(#skipMock:Calls(), 2, "stored entry still serves later hit")

local overrideMock = L.Mock()
overrideMock:Reply(E.Methods.Get, "https://cache.test/override", { Status = 200, Body = "over" })
local overrideSession = L.New({ mock = overrideMock, retries = 0 })
overrideSession:Get("https://cache.test/override", { cache = 60 })
local overrideHit = overrideSession:Get("https://cache.test/override", { cache = 60 })
suite:eq(overrideHit.FromCache, true, "per-call cache enables cache when session is 0")
suite:eq(#overrideMock:Calls(), 1, "per-call cache sends one request")

-- POST never cached -----------------------------------------------------------
local postMock = L.Mock()
postMock:Reply(E.Methods.Post, "https://cache.test/post", { Status = 200, Body = "post" })
local postSession = L.New({ mock = postMock, cache = 60, retries = 0 })
postSession:Post("https://cache.test/post", { body = "a" })
local postSecond = postSession:Post("https://cache.test/post", { body = "a" })
suite:eq(postSecond.FromCache, false, "POST never cached")
suite:eq(#postMock:Calls(), 2, "POST sends each time")

-- TTL expiry ------------------------------------------------------------------
local ttlMock = L.Mock()
local ttlCount = 0
ttlMock:Reply(E.Methods.Get, "https://cache.test/ttl", function()
	ttlCount += 1
	return { Status = 200, Body = "ttl" .. tostring(ttlCount) }
end)
local ttlSession = L.New({ mock = ttlMock, cache = 0.03, retries = 0 })
ttlSession:Get("https://cache.test/ttl")
Harness.task.wait(0.06)
local expired = ttlSession:Get("https://cache.test/ttl")
suite:eq(expired.FromCache, false, "entry expires after TTL")
suite:eq(expired.Body, "ttl2", "expired entry refetched")
suite:eq(#ttlMock:Calls(), 2, "expired entry sends second request")

-- Cache key includes auth and cookies ----------------------------------------
local authMock = L.Mock()
authMock:Reply(E.Methods.Get, "https://cache.test/auth", function(request)
	return { Status = 200, Body = tostring(request.Headers.Authorization) }
end)
local authSession = L.New({ mock = authMock, cache = 60, retries = 0 })
local authA = authSession:Get("https://cache.test/auth", { auth = L.Bearer("A") })
local authB = authSession:Get("https://cache.test/auth", { auth = L.Bearer("B") })
local authA2 = authSession:Get("https://cache.test/auth", { auth = L.Bearer("A") })
suite:eq(authA.Body, "Bearer A", "auth A body")
suite:eq(authB.Body, "Bearer B", "auth B body")
suite:eq(authA2.Body, "Bearer A", "auth A cached body")
suite:eq(authA2.FromCache, true, "auth A repeat is cached")
suite:eq(#authMock:Calls(), 2, "different auth values do not share cache")

local cookieKeyMock = L.Mock()
cookieKeyMock:Reply(E.Methods.Get, "https://cache.test/cookie", function(request)
	return { Status = 200, Body = tostring(request.Headers.Cookie) }
end)
local cookieKeySession = L.New({ mock = cookieKeyMock, cache = 60, retries = 0 })
local ckA = cookieKeySession:Get("https://cache.test/cookie", { headers = { Cookie = "a=1" } })
local ckB = cookieKeySession:Get("https://cache.test/cookie", { headers = { Cookie = "a=2" } })
local ckA2 = cookieKeySession:Get("https://cache.test/cookie", { headers = { Cookie = "a=1" } })
suite:eq(ckA.Body, "a=1", "cookie A body")
suite:eq(ckB.Body, "a=2", "cookie B body")
suite:eq(ckA2.FromCache, true, "cookie A repeat is cached")
suite:eq(ckA2.Body, "a=1", "cookie A cached body")
suite:eq(#cookieKeyMock:Calls(), 2, "different cookies do not share cache")

local keyHeaderMock = L.Mock()
keyHeaderMock:Reply(E.Methods.Get, "https://cache.test/key", { Status = 200, Body = "k" })
local keyHeaderSession = L.New({ mock = keyHeaderMock, cache = 60, retries = 0 })
keyHeaderSession:Get("https://cache.test/key", { headers = { ["X-Tenant"] = "one" } })
keyHeaderSession:Get("https://cache.test/key", { headers = { ["X-Tenant"] = "two" } })
suite:eq(#keyHeaderMock:Calls(), 2, "different request headers do not share cache")

-- Secret headers skip cache ---------------------------------------------------
local secretMock = L.Mock()
secretMock:Reply(E.Methods.Get, "https://cache.test/secret", { Status = 200, Body = "secret" })
local secretSession = L.New({ mock = secretMock, cache = 60, retries = 0 })
local secret = Harness.fakeSecret()
secretSession:Get("https://cache.test/secret", { headers = { ["X-Secret"] = secret } })
local secretSecond = secretSession:Get("https://cache.test/secret", { headers = { ["X-Secret"] = secret } })
suite:eq(secretSecond.FromCache, false, "Secret header skips cache")
suite:eq(#secretMock:Calls(), 2, "Secret header sends both requests")
suite:eq(secretMock:Calls()[1].Headers["X-Secret"], secret, "Secret header reaches mock")
suite:eq(secretSession:Stats().CacheHits, 0, "Secret header no cache hits")

-- ETag revalidation -----------------------------------------------------------
local etagMock = L.Mock()
local etagCount = 0
etagMock:Reply(E.Methods.Get, "https://cache.test/etag", function()
	etagCount += 1
	if etagCount == 1 then
		return {
			Status = 200,
			StatusText = "OK",
			Headers = { ETag = '"v1"', ["X-Original"] = "old" },
			Body = '{"v":1}',
		}
	elseif etagCount == 2 then
		return {
			Status = 304,
			StatusText = "Not Modified",
			Headers = { ["X-New"] = "new" },
			Body = "",
		}
	end
	return { Status = 200, Body = "unexpected" }
end)
local etagSession = L.New({ mock = etagMock, cache = 0.05, retries = 0 })
local etagFirst = etagSession:Get("https://cache.test/etag")
suite:eq(etagFirst.FromCache, false, "etag first not cached")
suite:eq(etagFirst.Body, '{"v":1}', "etag first body")
Harness.task.wait(0.08)
local etagSecond = etagSession:Get("https://cache.test/etag")
suite:eq(etagSecond.OK, true, "304 revalidation OK")
suite:eq(etagSecond.FromCache, true, "304 revalidation from cache")
suite:eq(etagSecond.Attempts, 1, "304 revalidation attempts 1")
suite:eq(etagSecond.Status, 200, "304 keeps stored status")
suite:eq(etagSecond.StatusText, "OK", "304 keeps stored status text")
suite:eq(etagSecond.Body, '{"v":1}', "304 reuses stored body")
suite:eq(etagSecond.Size, 7, "304 keeps stored size")
suite:eq(etagSecond.Headers["X-Original"], "old", "304 keeps stored headers")
suite:eq(etagSecond.Headers["X-New"], "new", "304 adds reply headers")
suite:eq(etagSecond:Header("etag"), '"v1"', "304 keeps ETag header")
suite:eq(etagMock:Calls()[2].Headers["If-None-Match"], '"v1"', "revalidation sends If-None-Match")
suite:eq(etagSession:Stats().CacheHits, 1, "304 counts cache hit")
suite:eq(etagSession:Stats().Requests, 2, "304 sends second request")
local etagThird = etagSession:Get("https://cache.test/etag")
suite:eq(etagThird.FromCache, true, "revalidated entry cached again")
suite:eq(etagThird.Attempts, 0, "fresh revalidated cache hit attempts 0")
suite:eq(#etagMock:Calls(), 2, "third GET uses refreshed cache")

local replaceMock = L.Mock()
local replaceCount = 0
replaceMock:Reply(E.Methods.Get, "https://cache.test/replace", function()
	replaceCount += 1
	if replaceCount == 1 then
		return { Status = 200, Headers = { ETag = '"old"' }, Body = "old body" }
	elseif replaceCount == 2 then
		return { Status = 200, Body = "new body" }
	end
	return { Status = 500, Body = "unexpected" }
end)
local replaceSession = L.New({ mock = replaceMock, cache = 0.03, retries = 0 })
replaceSession:Get("https://cache.test/replace")
Harness.task.wait(0.06)
local replaced = replaceSession:Get("https://cache.test/replace")
suite:eq(replaced.FromCache, false, "expired entry without 304 is refetched")
suite:eq(replaced.Body, "new body", "200 replaces old entry")
local replacedHit = replaceSession:Get("https://cache.test/replace")
suite:eq(replacedHit.FromCache, true, "replacement entry cached")
suite:eq(replacedHit.Body, "new body", "replacement cached body")
suite:eq(#replaceMock:Calls(), 2, "replacement entry needs no new request")

-- Shared in-flight GET --------------------------------------------------------
local sharedMock = L.Mock()
sharedMock:Reply(E.Methods.Get, "https://cache.test/shared", {
	Status = 200,
	Body = "shared",
	Delay = 0.04,
	Headers = { ["X-Shared"] = "1" },
})
local sharedSession = L.New({ mock = sharedMock, cache = 60, retries = 0 })
local sharedResults = {}
local sharedDone = 0
Harness.await(function()
	Harness.task.spawn(function()
		sharedResults[1] = sharedSession:Get("https://cache.test/shared")
		sharedDone += 1
	end)
	Harness.waitFor(function()
		return #sharedMock:Calls() >= 1
	end, 2)
	Harness.task.spawn(function()
		sharedResults[2] = sharedSession:Get("https://cache.test/shared")
		sharedDone += 1
	end)
	Harness.waitFor(function()
		return sharedDone == 2
	end, 2)
end)
suite:eq(sharedDone, 2, "both shared calls finished")
suite:eq(sharedResults[1].OK, true, "first shared call ok")
suite:eq(sharedResults[1].FromCache, false, "owner call not from cache")
suite:eq(sharedResults[1].Attempts, 1, "owner call attempts 1")
suite:eq(sharedResults[2].OK, true, "shared call ok")
suite:eq(sharedResults[2].FromCache, true, "shared call marked from cache")
suite:eq(sharedResults[2].Attempts, 0, "shared call attempts 0")
suite:eq(sharedResults[2].Body, "shared", "shared call body")
suite:eq(sharedResults[2]:Header("x-shared"), "1", "shared call headers")
suite:check(sharedResults[1] ~= sharedResults[2], "shared responses are separate tables")
sharedResults[2].Headers["X-Mut"] = "1"
suite:eq(sharedResults[1].Headers["X-Mut"], nil, "shared response headers are copies")
suite:eq(#sharedMock:Calls(), 1, "shared calls send one request")
local sharedStats = sharedSession:Stats()
suite:eq(sharedStats.Calls, 2, "shared stats Calls")
suite:eq(sharedStats.Requests, 1, "shared stats Requests")
suite:eq(sharedStats.Shared, 1, "shared stats Shared")
suite:eq(sharedStats.CacheHits, 0, "shared stats CacheHits 0")
local sharedHit = sharedSession:Get("https://cache.test/shared")
suite:eq(sharedHit.FromCache, true, "shared reply stored for next GET")
suite:eq(sharedHit.Attempts, 0, "shared stored hit attempts 0")
suite:eq(sharedHit.Headers["X-Mut"], nil, "stored headers untouched by shared mutation")
suite:eq(#sharedMock:Calls(), 1, "shared stored hit sends no request")

-- Cache-Control rules ---------------------------------------------------------
local noStoreMock = L.Mock()
noStoreMock:Reply(E.Methods.Get, "https://cache.test/nostore", {
	Status = 200,
	Headers = { ["Cache-Control"] = "no-store" },
	Body = "nope",
})
local noStoreSession = L.New({ mock = noStoreMock, cache = 60, retries = 0 })
noStoreSession:Get("https://cache.test/nostore")
local noStoreSecond = noStoreSession:Get("https://cache.test/nostore")
suite:eq(noStoreSecond.FromCache, false, "response no-store not cached")
suite:eq(#noStoreMock:Calls(), 2, "response no-store sends twice")

local deleteMock = L.Mock()
local deleteCount = 0
deleteMock:Reply(E.Methods.Get, "https://cache.test/deletestore", function()
	deleteCount += 1
	if deleteCount == 1 then
		return { Status = 200, Headers = { ETag = '"v1"' }, Body = "a" }
	elseif deleteCount == 2 then
		return { Status = 200, Headers = { ["Cache-Control"] = "no-store" }, Body = "b" }
	end
	return { Status = 200, Body = "c" }
end)
local deleteSession = L.New({ mock = deleteMock, cache = 0.03, retries = 0 })
deleteSession:Get("https://cache.test/deletestore")
Harness.task.wait(0.06)
local deleted = deleteSession:Get("https://cache.test/deletestore")
suite:eq(deleted.FromCache, false, "no-store revalidation response not from cache")
suite:eq(deleted.Body, "b", "no-store revalidation body")
local afterDelete = deleteSession:Get("https://cache.test/deletestore")
suite:eq(afterDelete.FromCache, false, "no-store deletes old entry")
suite:eq(afterDelete.Body, "c", "next request refetched after no-store")
suite:eq(#deleteMock:Calls(), 3, "no-store deletion caused third request")

local reqNoCacheMock = L.Mock()
local reqNoCacheCount = 0
reqNoCacheMock:Reply(E.Methods.Get, "https://cache.test/reqnocache", function()
	reqNoCacheCount += 1
	return { Status = 200, Body = "call" .. tostring(reqNoCacheCount) }
end)
local reqNoCacheSession = L.New({ mock = reqNoCacheMock, cache = 60, retries = 0 })
reqNoCacheSession:Get("https://cache.test/reqnocache")
local reqNoCache = reqNoCacheSession:Get("https://cache.test/reqnocache", {
	headers = { ["Cache-Control"] = "no-cache" },
})
suite:eq(reqNoCache.FromCache, false, "request no-cache skips cache read")
suite:eq(reqNoCache.Body, "call2", "request no-cache sends request")
local reqNoCacheHit = reqNoCacheSession:Get("https://cache.test/reqnocache")
suite:eq(reqNoCacheHit.FromCache, true, "request no-cache skips cache write")
suite:eq(reqNoCacheHit.Body, "call1", "old cache entry still used")
suite:eq(#reqNoCacheMock:Calls(), 2, "request no-cache sent one extra call")

local reqNoStore = reqNoCacheSession:Get("https://cache.test/reqnocache", {
	headers = { ["Cache-Control"] = "No-Store" },
})
suite:eq(reqNoStore.FromCache, false, "request no-store skips cache")
suite:eq(reqNoStore.Body, "call3", "request no-store sends request")
suite:eq(#reqNoCacheMock:Calls(), 3, "request no-store call count")

local respNoCacheMock = L.Mock()
respNoCacheMock:Reply(E.Methods.Get, "https://cache.test/respnocache", {
	Status = 200,
	Headers = { ["Cache-Control"] = "no-cache" },
	Body = "stored",
})
local respNoCacheSession = L.New({ mock = respNoCacheMock, cache = 60, retries = 0 })
local respNoCacheFirst = respNoCacheSession:Get("https://cache.test/respnocache")
local respNoCacheSecond = respNoCacheSession:Get("https://cache.test/respnocache")
suite:eq(respNoCacheFirst.FromCache, false, "response no-cache first not cached")
suite:eq(respNoCacheSecond.FromCache, true, "response no-cache is still stored")
suite:eq(respNoCacheSecond.Body, "stored", "response no-cache cached body")
suite:eq(#respNoCacheMock:Calls(), 1, "response no-cache sends one request")

-- maxBytes applies to cached replies and revalidations --------------------------
local maxBytesMock = L.Mock()
maxBytesMock:Reply(E.Methods.Get, "https://cache.test/maxbytes", { Status = 200, StatusText = "OK", Body = "12345" })
local maxBytesSession = L.New({ mock = maxBytesMock, cache = 60, retries = 0 })
maxBytesSession:Get("https://cache.test/maxbytes")
local limitedHit = maxBytesSession:Get("https://cache.test/maxbytes", { maxBytes = 3 })
suite:eq(limitedHit.OK, false, "cached maxBytes not OK")
suite:eq(limitedHit.Error, E.Errors.TooLarge, "cached maxBytes TooLarge")
suite:eq(limitedHit.Status, 200, "cached maxBytes keeps status")
suite:eq(limitedHit.Body, "", "cached maxBytes drops body")
suite:eq(limitedHit.Size, 5, "cached maxBytes keeps true size")
suite:eq(limitedHit.Attempts, 0, "cached maxBytes attempts 0")
suite:eq(limitedHit.FromCache, true, "cached maxBytes from cache")
suite:eq(maxBytesSession:Stats().Errors, 1, "cached maxBytes counts error")
suite:eq(maxBytesSession:Stats().CacheHits, 0, "cached maxBytes not a cache hit")
suite:eq(#maxBytesMock:Calls(), 1, "cached maxBytes sends no request")
local allowedHit = maxBytesSession:Get("https://cache.test/maxbytes")
suite:eq(allowedHit.OK, true, "cached maxBytes larger limit succeeds")
suite:eq(allowedHit.Body, "12345", "cached maxBytes larger limit body")
suite:eq(maxBytesSession:Stats().CacheHits, 1, "cached maxBytes larger limit counts hit")

local max304Mock = L.Mock()
local max304Count = 0
max304Mock:Reply(E.Methods.Get, "https://cache.test/max304", function()
	max304Count += 1
	if max304Count == 1 then
		return { Status = 200, StatusText = "OK", Headers = { ETag = '"e"' }, Body = "12345" }
	end
	return { Status = 304, Headers = {}, Body = "" }
end)
local max304Session = L.New({ mock = max304Mock, cache = 0.02, retries = 0 })
max304Session:Get("https://cache.test/max304")
Harness.task.wait(0.05)
local limited304 = max304Session:Get("https://cache.test/max304", { maxBytes = 3 })
suite:eq(limited304.OK, false, "304 maxBytes not OK")
suite:eq(limited304.Error, E.Errors.TooLarge, "304 maxBytes TooLarge")
suite:eq(limited304.Status, 200, "304 maxBytes keeps stored status")
suite:eq(limited304.Body, "", "304 maxBytes drops body")
suite:eq(limited304.Size, 5, "304 maxBytes keeps true size")
suite:eq(limited304.Attempts, 1, "304 maxBytes attempts 1")
suite:eq(limited304.FromCache, true, "304 maxBytes from cache")
suite:eq(#max304Mock:Calls(), 2, "304 maxBytes sends revalidation")
suite:eq(max304Session:Stats().CacheHits, 0, "304 maxBytes not a cache hit")
suite:eq(max304Session:Stats().Errors, 1, "304 maxBytes counts error")
local allowed304 = max304Session:Get("https://cache.test/max304")
suite:eq(allowed304.OK, true, "304 larger limit succeeds")
suite:eq(allowed304.Body, "12345", "304 larger limit body")
suite:eq(allowed304.Attempts, 1, "304 larger limit revalidates")
suite:eq(allowed304.FromCache, true, "304 larger limit from cache")
suite:eq(#max304Mock:Calls(), 3, "304 larger limit sends revalidation")

local sharedMaxMock = L.Mock()
sharedMaxMock:Reply(E.Methods.Get, "https://cache.test/sharedmax", {
	Status = 200,
	Body = "12345",
	Delay = 0.04,
})
local sharedMaxSession = L.New({ mock = sharedMaxMock, cache = 60, retries = 0 })
local sharedOwnerRes
local sharedWaiterRes
Harness.await(function()
	Harness.task.spawn(function()
		sharedOwnerRes = sharedMaxSession:Get("https://cache.test/sharedmax")
	end)
	Harness.waitFor(function()
		return #sharedMaxMock:Calls() >= 1
	end, 2)
	Harness.task.spawn(function()
		sharedWaiterRes = sharedMaxSession:Get("https://cache.test/sharedmax", { maxBytes = 3 })
	end)
	Harness.waitFor(function()
		return sharedOwnerRes ~= nil and sharedWaiterRes ~= nil
	end, 2)
end)
suite:eq(sharedOwnerRes.OK, true, "shared maxBytes owner ok")
suite:eq(sharedOwnerRes.Body, "12345", "shared maxBytes owner body")
suite:eq(sharedWaiterRes.OK, false, "shared maxBytes waiter not ok")
suite:eq(sharedWaiterRes.Error, E.Errors.TooLarge, "shared maxBytes waiter TooLarge")
suite:eq(sharedWaiterRes.Body, "", "shared maxBytes waiter drops body")
suite:eq(sharedWaiterRes.Size, 5, "shared maxBytes waiter keeps size")
suite:eq(sharedWaiterRes.Attempts, 0, "shared maxBytes waiter attempts 0")
suite:eq(sharedWaiterRes.FromCache, true, "shared maxBytes waiter from cache")
suite:eq(sharedMaxSession:Stats().Shared, 1, "shared maxBytes stats Shared")
suite:eq(sharedMaxSession:Stats().Errors, 1, "shared maxBytes stats Errors")

-- Non-2xx not stored ----------------------------------------------------------
local errorMock = L.Mock()
errorMock:Reply(E.Methods.Get, "https://cache.test/error", { Status = 404, Body = "missing" })
local errorSession = L.New({ mock = errorMock, cache = 60, retries = 0 })
local err1 = errorSession:Get("https://cache.test/error")
local err2 = errorSession:Get("https://cache.test/error")
suite:eq(err1.Error, E.Errors.HttpStatus, "404 error status")
suite:eq(err2.FromCache, false, "404 not cached")
suite:eq(#errorMock:Calls(), 2, "404 sends each time")

-- ClearCache and generation ---------------------------------------------------
local clearMock = L.Mock()
clearMock:Reply(E.Methods.Get, "https://cache.test/clear", { Status = 200, Body = "clear" })
local clearSession = L.New({ mock = clearMock, cache = 60, retries = 0 })
clearSession:Get("https://cache.test/clear")
clearSession:ClearCache()
local afterClear = clearSession:Get("https://cache.test/clear")
suite:eq(afterClear.FromCache, false, "ClearCache removes entry")
suite:eq(#clearMock:Calls(), 2, "ClearCache causes new request")

local genMock = L.Mock()
local genCalls = 0
genMock:Reply(E.Methods.Get, "https://cache.test/gen", function()
	genCalls += 1
	return { Status = 200, Body = "gen" .. tostring(genCalls), Delay = if genCalls == 1 then 0.04 else 0 }
end)
local genSession = L.New({ mock = genMock, cache = 60, retries = 0 })
local genResults = {}
local genDone = 0
Harness.await(function()
	Harness.task.spawn(function()
		genResults[1] = genSession:Get("https://cache.test/gen")
		genDone += 1
	end)
	Harness.waitFor(function()
		return #genMock:Calls() >= 1
	end, 2)
	genSession:ClearCache()
	Harness.task.spawn(function()
		genResults[2] = genSession:Get("https://cache.test/gen")
		genDone += 1
	end)
	Harness.waitFor(function()
		return genDone == 2
	end, 2)
end)
suite:eq(genDone, 2, "in-flight calls after ClearCache finish")
suite:eq(genResults[1].OK, true, "old generation owner ok")
suite:eq(genResults[2].OK, true, "old generation shared waiter ok")
suite:eq(genResults[2].FromCache, true, "old generation waiter still shares")
suite:eq(genResults[2].Attempts, 0, "old generation shared attempts 0")
suite:eq(#genMock:Calls(), 1, "old generation shared one request")
local genAfter = genSession:Get("https://cache.test/gen")
suite:eq(genAfter.FromCache, false, "old generation call did not store")
suite:eq(genAfter.Body, "gen2", "next call refetched")
suite:eq(#genMock:Calls(), 2, "next call sent second request")

-- Direct Cache module eviction and generation ---------------------------------
local store = Cache.New()
for i = 1, 256 do
	Cache.Store(store, "k" .. tostring(i), {
		Status = 200,
		StatusText = "OK",
		Headers = {},
		Body = "b",
		StoredAt = 0,
		TTL = 60,
		ETag = nil,
	})
end
suite:eq(#store.order, 256, "cache holds 256 entries")
Cache.Store(store, "k257", {
	Status = 200,
	StatusText = "OK",
	Headers = {},
	Body = "b",
	StoredAt = 0,
	TTL = 60,
	ETag = nil,
})
suite:eq(#store.order, 256, "cache evicts down to 256")
suite:check(store.entries.k1 == nil, "oldest entry evicted")
suite:check(store.entries.k257 ~= nil, "newest entry stored")
Cache.Store(store, "k257", {
	Status = 200,
	StatusText = "OK",
	Headers = {},
	Body = "b2",
	StoredAt = 0,
	TTL = 60,
	ETag = nil,
})
suite:eq(#store.order, 256, "replacing entry does not change order size")
local orderCount = 0
for _, key in ipairs(store.order) do
	if key == "k257" then
		orderCount += 1
	end
end
suite:eq(orderCount, 1, "no duplicate order entry")
local pending, owner = Cache.BeginPending(store, "pk")
suite:eq(owner, true, "BeginPending first owner")
local pendingAgain, ownerAgain = Cache.BeginPending(store, "pk")
suite:eq(pendingAgain, pending, "BeginPending returns existing pending")
suite:eq(ownerAgain, false, "BeginPending existing not owner")
local genBefore = store.generation
Cache.Clear(store)
suite:eq(store.generation, genBefore + 1, "Clear bumps generation")
suite:eq(next(store.entries), nil, "Clear empties entries")
suite:eq(next(store.order), nil, "Clear empties order")
suite:check(store.pending.pk ~= nil, "Clear keeps pending waiters")

assert(suite:report())
