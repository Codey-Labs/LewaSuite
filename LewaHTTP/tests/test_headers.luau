local Harness = require("./harness")
local Headers = Harness.loadFile("Internal/Headers")
local suite = Harness.suite("headers")

local normalized = Headers.Normalize({ ["X-Test"] = "ok", ["Authorization"] = "Bearer a" })
suite:eq(normalized.OK, true, "normalize valid")
suite:eq(#normalized.Entries, 2, "normalize count")
suite:eq(normalized.Entries[1].Lower, "authorization", "sorted entries 1")
suite:eq(normalized.Entries[2].Lower, "x-test", "sorted entries 2")
suite:eq(normalized.Entries[2].Name, "X-Test", "original name kept")

suite:eq(Headers.Normalize({ ["Bad Name"] = "x" }).OK, false, "space in header name rejected")
suite:eq(Headers.Normalize({ [":bad"] = "x" }).OK, false, "colon in header name rejected")
suite:eq(Headers.Normalize({ ["X-Test"] = "a\r\nb" }).OK, false, "CRLF header value rejected")
suite:eq(Headers.Normalize({ ["X-Test"] = "a\0b" }).OK, false, "NUL header value rejected")
suite:eq(Headers.Normalize({ ["X-Test"] = 5 }).OK, false, "non-string header value rejected")
suite:eq(Headers.Normalize({ ["Host"] = "x" }).OK, false, "locked host rejected")
suite:eq(Headers.Normalize({ ["User-Agent"] = "x" }).OK, false, "locked user-agent rejected")
suite:eq(Headers.Normalize({ ["Roblox-Id"] = "x" }).OK, false, "locked roblox-id rejected")
suite:eq(Headers.Normalize({ ["Content-Length"] = "1" }).OK, false, "locked content-length rejected")
suite:eq(Headers.Normalize({ ["X-A"] = "1", ["x-a"] = "2" }).OK, false, "duplicate case-insensitive rejected")
suite:check(Headers.IsLocked("HOST"), "IsLocked case-insensitive")
suite:check(not Headers.IsLocked("authorization"), "authorization not locked")

local secret = Harness.fakeSecret()
local secretHeaders = Headers.Normalize({ ["X-Secret"] = secret })
suite:eq(secretHeaders.OK, true, "Secret header accepted")
local keyOk = Headers.CacheKey(secretHeaders.Entries)
suite:eq(keyOk, false, "Secret skips cache key")

local defaults = Headers.Normalize({ ["X-One"] = "1", ["X-Two"] = "2" }).Entries
local extras = Headers.Normalize({ ["x-two"] = "override", ["X-Three"] = "3" }).Entries
local merged = Headers.Merge(defaults, extras)
suite:eq(#merged, 3, "merge count")
suite:eq(Headers.Find(merged, "x-two").Value, "override", "merge replaces case-insensitively")
suite:eq(Headers.Find(defaults, "x-two").Value, "2", "merge does not mutate defaults")
suite:eq(Headers.Has(merged, "x-three"), true, "merge appends")
Headers.Set(merged, "X-Four", "4")
suite:eq(Headers.Find(merged, "x-four").Value, "4", "Set adds")
Headers.Set(merged, "x-one", "new")
suite:eq(Headers.Find(merged, "x-one").Value, "new", "Set replaces")
local tableHeaders = Headers.ToTable(merged)
suite:eq(tableHeaders["X-Four"], "4", "ToTable keeps names")

local noStore = Headers.Normalize({ ["Cache-Control"] = "private, no-store" }).Entries
suite:eq(Headers.HasNoStore(noStore), true, "no-store detected")
local noCache = Headers.Normalize({ ["cache-control"] = "max-age=0, no-cache" }).Entries
suite:eq(Headers.HasNoStore(noCache), true, "no-cache detected")
local allowStore = Headers.Normalize({ ["Cache-Control"] = "max-age=60" }).Entries
suite:eq(Headers.HasNoStore(allowStore), false, "other directives not no-store")

local key1, text1 = Headers.CacheKey(Headers.Normalize({ ["X-A"] = "1", ["X-B"] = "2" }).Entries)
local key2, text2 = Headers.CacheKey(Headers.Normalize({ ["X-B"] = "2", ["X-A"] = "1" }).Entries)
suite:eq(key1, true, "cache key ok")
suite:eq(text1, text2, "cache key stable across order")
suite:eq(text1, "x-a:1\nx-b:2", "cache key text")

suite:eq(Headers.GetResponse({ ["Content-Type"] = "json" }, "content-type"), "json", "response get is case-insensitive")
suite:eq(Headers.GetResponse({}, "etag"), nil, "response get missing")
suite:eq(Headers.HasNoStoreResponse({ ["Cache-Control"] = "no-store" }), true, "response no-store")
suite:eq(Headers.HasNoStoreResponse({ ["Cache-Control"] = "no-cache" }), false, "response no-cache is not no-store")
suite:eq(Headers.HasNoStoreResponse({ ["Cache-Control"] = "public" }), false, "response other cache control")
local mergedResponse = Headers.MergeResponse({ ETag = "old", ["X-A"] = "1" }, { etag = "new" })
suite:eq(mergedResponse["X-A"], "1", "response merge keeps base")
suite:eq(Headers.GetResponse(mergedResponse, "etag"), "new", "response merge overrides case-insensitively")
suite:eq(mergedResponse.ETag, nil, "response merge removes old case key")

assert(suite:report())
