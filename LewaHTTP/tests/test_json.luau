local Harness = require("./harness")
local JSON = Harness.loadFile("Internal/JSON")
local Response = Harness.loadFile("Internal/Response")
local Enums = Harness.loadFile("Enums")
local suite = Harness.suite("json")

local ok, text = JSON.Encode({ name = "Ada", n = 3, tags = { "a", "b" } })
suite:eq(ok, true, "encode ok")
local decodedOk, value = JSON.Decode(text)
suite:eq(decodedOk, true, "decode ok")
suite:eq(value.name, "Ada", "decoded name")
suite:eq(value.n, 3, "decoded number")
suite:eq(value.tags[2], "b", "decoded array")

local emptyOk, emptyText = JSON.Encode({})
suite:eq(emptyOk, true, "encode empty ok")
suite:eq(emptyText, "[]", "empty table encodes as []")
local nestedOk, nestedText = JSON.Encode({ items = {}, ok = true })
suite:eq(nestedOk, true, "nested empty encode ok")
suite:eq(nestedText, '{"items":[],"ok":true}', "nested empty encodes as []")
suite:eq(JSON.Encode({ a = 0 / 0 }), false, "encode NaN fails")
suite:eq(JSON.Encode({ a = function() end }), false, "encode function fails")
suite:eq(JSON.Decode("not json"), false, "decode invalid fails")
suite:eq(JSON.Decode(""), false, "decode empty fails")
local nullOk, nullValue = JSON.Decode("null")
suite:eq(nullOk, true, "decode null ok")
suite:eq(nullValue, nil, "JSON null decodes to nil")

local res = Response.FromReply(
	"https://x.com/a",
	200,
	"OK",
	{ ["Content-Type"] = "application/json" },
	'{"id":1,"name":"Ada"}',
	1,
	0.5,
	false
)
suite:eq(res.OK, true, "response OK")
suite:eq(res.Data, nil, "Data empty before JSON")
local data = res:JSON()
suite:eq(data.id, 1, "JSON method decodes")
suite:eq(res.Data, data, "JSON caches Data")
suite:eq(res:JSON(), data, "second JSON returns cached")
suite:eq(res:Header("content-type"), "application/json", "Header case-insensitive")
suite:eq(res:Header("missing"), nil, "Header missing nil")
suite:eq(res:Header(5), nil, "Header bad name nil")

local badJson = Response.FromReply("https://x.com", 200, "OK", {}, "not json", 1, 0, false)
suite:eq(badJson:JSON(), nil, "invalid JSON returns nil")
suite:eq(badJson.Data, nil, "invalid JSON leaves Data nil")
local emptyJson = Response.FromReply("https://x.com", 200, "OK", {}, "", 1, 0, false)
suite:eq(emptyJson:JSON(), nil, "empty body JSON returns nil")

local notFound = Response.FromReply("https://x.com", 404, "Not Found", { ["X-A"] = "1" }, "missing", 1, 0.2, false)
suite:eq(notFound.OK, false, "404 not OK")
suite:eq(notFound.Status, 404, "404 status kept")
suite:eq(notFound.Body, "missing", "404 body kept")
notFound.Error = Enums.Errors.HttpStatus
local copied = Response.Copy(notFound, 2.5, true, 0)
suite:eq(copied.OK, false, "copy keeps OK")
suite:eq(copied.Error, Enums.Errors.HttpStatus, "copy keeps error")
suite:eq(copied.Elapsed, 2.5, "copy sets elapsed")
suite:eq(copied.FromCache, true, "copy sets fromCache")
suite:eq(copied.Attempts, 0, "copy sets attempts")
suite:check(copied.Headers ~= notFound.Headers, "copy has new headers table")
copied.Headers["X-A"] = "changed"
suite:eq(notFound.Headers["X-A"], "1", "copy header mutation does not leak")
suite:eq(copied.Data, nil, "copy clears Data")

local failure = Response.Failure("https://x.com", Enums.Errors.Network, "down", 3, 1.5)
suite:eq(failure.OK, false, "failure not OK")
suite:eq(failure.Status, nil, "failure status nil")
suite:eq(failure.Error, Enums.Errors.Network, "failure error")
suite:eq(failure.ErrorText, "down", "failure text")
suite:eq(failure.Attempts, 3, "failure attempts")
suite:eq(failure.Size, 0, "failure size 0")

local tooLarge = Response.TooLarge("https://x.com", 200, "OK", { ["X-Test"] = "1" }, 50, 10, 1, 0.1)
suite:eq(tooLarge.OK, false, "too large not OK")
suite:eq(tooLarge.Error, Enums.Errors.TooLarge, "too large error")
suite:eq(tooLarge.Status, 200, "too large keeps status")
suite:eq(tooLarge.Headers["X-Test"], "1", "too large keeps headers")
suite:eq(tooLarge.Body, "", "too large drops body")
suite:eq(tooLarge.Size, 50, "too large keeps size")
suite:eq(tooLarge.ErrorText, "Body is 50 bytes; limit is 10 bytes", "too large text")

assert(suite:report())
