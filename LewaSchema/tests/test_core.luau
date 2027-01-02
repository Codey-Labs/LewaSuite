local Harness = require("./harness")
local L = Harness.LoadMain()
local Codes = L.Enums.Codes

local suite = Harness.suite("core")

local function ok(schema, value, label)
	local result = schema:Validate(value)
	suite:check(result.OK == true, (label or "ok") .. " should pass")
	return result
end

local function fails(schema, value, code, label)
	local result = schema:Validate(value)
	if result.OK then
		suite:fail((label or "fails") .. " should fail")
		return result
	end
	local actual = result.Issues[1].Code
	suite:eq(actual, code, (label or "fails") .. " code")
	return result
end

-- Module shape ---------------------------------------------------------------

suite:eq(L.Version, "1.0.0", "version")
suite:check(table.isfrozen(L), "module table is frozen")
local base = L.String()
suite:check(table.isfrozen(base), "schema table is frozen")
suite:eq(type(L.String), "function", "String is a function")
suite:eq(type(L.Object), "function", "Object is a function")
suite:check(L.Types == nil, "internal Types is not exported")
suite:check(L.String():Validate("x").OK, "base schema works")
suite:check(type(L.Enums) == "table", "Enums is exported")
suite:check(table.isfrozen(L.Enums), "Enums is frozen")
suite:eq(getmetatable(L.Enums), nil, "Enums is a plain static table")
suite:check(L.Enums.Codes == Codes, "Enums.Codes is the code table")
suite:check(type(Codes) == "table", "Codes is exported")
suite:check(table.isfrozen(Codes), "Codes is frozen")
local codeNames = {
	"InvalidType",
	"MissingField",
	"UnknownKey",
	"TooSmall",
	"TooLarge",
	"WrongLength",
	"NotFinite",
	"PatternMismatch",
	"InvalidFormat",
	"NotInteger",
	"NotMultiple",
	"NoMatch",
	"NotUnique",
	"NotDense",
	"Custom",
	"DefaultFailed",
	"InvalidVersion",
	"VersionTooNew",
	"UpgradeFailed",
}
local seenCodes = {}
for _, name in ipairs(codeNames) do
	local code = Codes[name]
	suite:check(code ~= nil, "code exists: " .. name)
	suite:eq(type(code), "userdata", "code is symbol: " .. name)
	suite:eq(tostring(code), "LewaSchema.Codes." .. name, "code tostring: " .. name)
	suite:check(seenCodes[code] == nil, "code is unique: " .. name)
	seenCodes[code] = true
end
suite:eq(#codeNames, 19, "all issue codes listed")
local sampleIssue = L.String():min(1):Validate("").Issues[1]
suite:check(sampleIssue.Code == Codes.TooSmall, "issue Code equals enum member")
suite:eq(tostring(sampleIssue.Code), "LewaSchema.Codes.TooSmall", "issue Code text")
suite:check(sampleIssue.Code ~= "TooSmall", "issue Code is not a string")

-- Result shape ---------------------------------------------------------------

local textSchema = L.String():min(1)
local good = textSchema:Validate("hi")
suite:eq(good.OK, true, "success OK")
suite:eq(good.Value, "hi", "success Value")
suite:eq(good.Issues, nil, "success has no Issues")
suite:eq(rawget(good, "Issues"), nil, "success omits Issues key")

local bad = textSchema:Validate("")
suite:eq(bad.OK, false, "failure OK")
suite:eq(bad.Value, nil, "failure has no Value")
suite:eq(rawget(bad, "Value"), nil, "failure omits Value key")
suite:eq(#bad.Issues, 1, "failure issue count")
suite:eq(bad.Issues[1].Path, "", "root issue path")
suite:eq(bad.Issues[1].Code, Codes.TooSmall, "issue code")
suite:eq(bad.Issues[1].Message, "Value must be at least 1 byte.", "issue message")

suite:eq(textSchema:IsValid("hi"), true, "IsValid true")
suite:eq(textSchema:IsValid(""), false, "IsValid false")
suite:eq(textSchema:IsValid(nil), false, "IsValid nil false")
suite:eq(L.Any():IsValid(nil), false, "IsValid wrong nil false")

-- Validate never throws for bad input
local pcallOk = pcall(function()
	textSchema:Validate(123)
	textSchema:Validate(nil)
	textSchema:Validate({})
	textSchema:Validate(0 / 0)
end)
suite:check(pcallOk, "Validate does not throw for bad data")

-- Chain immutability
local one = L.String():min(1)
local two = one:max(3)
suite:eq(one:IsValid("abcd"), true, "old schema unchanged after chain")
suite:eq(two:IsValid("abcd"), false, "new schema has max")
suite:eq(one:IsValid("abcd"), true, "old schema still unchanged")
suite:check(one ~= two, "chain returns a new schema")
suite:check(table.isfrozen(two), "chained schema is frozen")

-- Defaults -------------------------------------------------------------------

local withDefault = L.String():default("Guest")
local defResult = ok(withDefault, nil, "default fills nil")
suite:eq(defResult.Value, "Guest", "default value")
suite:eq(ok(withDefault, "Ada", "default keeps input").Value, "Ada", "default keeps input value")

local freshCalls = 0
local fresh = L.String():default(function()
	freshCalls += 1
	return "v" .. freshCalls
end)
suite:eq(ok(fresh, nil, "function default 1").Value, "v1", "function default first value")
suite:eq(ok(fresh, nil, "function default 2").Value, "v2", "function default fresh value")
suite:eq(freshCalls, 2, "function default called each nil")

local arrDefault = L.Array(L.String()):default(function()
	return {}
end)
local d1 = arrDefault:Validate(nil)
local d2 = arrDefault:Validate(nil)
suite:check(d1.OK and d2.OK, "table defaults through function pass")
suite:check(d1.Value ~= d2.Value, "table default is fresh each time")

suite:throws(function()
	L.Array(L.String()):default({})
end, "table default literal raises build error")
suite:throws(function()
	L.String():default(nil)
end, "nil default raises build error")
local badDefault = L.Number():min(5):default(1)
fails(badDefault, nil, Codes.TooSmall, "default goes through checks")
fails(L.String():default(5), nil, Codes.InvalidType, "wrong default type fails checks")
ok(L.String():min(3):default("okay"), nil, "valid default passes checks")

local raisingDefault = L.String():default(function()
	error("boom")
end)
local defaultFail = fails(raisingDefault, nil, Codes.DefaultFailed, "raising default is an issue")
suite:check(defaultFail.Issues[1].Message ~= nil, "default failure has a message")
suite:check(
	pcall(function()
		raisingDefault:Validate(nil)
	end),
	"raising default does not throw"
)

local nullableDefault = L.String():nullable():default("x")
suite:eq(ok(nullableDefault, nil, "nullable with default").Value, "x", "default runs before nil acceptance")

-- Nil and nullable -----------------------------------------------------------

local onlyNil = L.Nil()
suite:eq(ok(onlyNil, nil, "Nil() accepts nil").Value, nil, "Nil() result")
fails(onlyNil, "x", Codes.InvalidType, "Nil() rejects a string")
fails(onlyNil, false, Codes.InvalidType, "Nil() rejects false")

local nilString = L.Nil(L.String())
suite:eq(ok(nilString, "a", "Nil(String()) accepts string").Value, "a", "Nil(String()) value")
suite:eq(ok(nilString, nil, "Nil(String()) accepts nil").Value, nil, "Nil(String()) nil value")
fails(nilString, 5, Codes.InvalidType, "Nil(String()) rejects number")
fails(L.Nil(L.String():max(3)), "abcd", Codes.TooLarge, "Nil(String():max) enforces max")
ok(L.Nil(L.String():max(3)), "abc", "Nil(String():max) accepts short string")

local nullableString = L.String():nullable()
suite:eq(ok(nullableString, nil, ":nullable accepts nil").Value, nil, "nullable nil value")
ok(nullableString, "x", ":nullable accepts string")
fails(nullableString, 5, Codes.InvalidType, ":nullable rejects number")

local anySchema = L.Any()
ok(anySchema, "x", "Any accepts string")
ok(anySchema, 5, "Any accepts number")
ok(anySchema, false, "Any accepts false")
ok(anySchema, {}, "Any accepts table")
fails(anySchema, nil, Codes.InvalidType, "Any rejects nil")
local anyNullable = L.Any():nullable()
suite:eq(ok(anyNullable, nil, "Any():nullable accepts nil").Value, nil, "Any nullable nil")
ok(anyNullable, false, "Any():nullable accepts false")
ok(L.Nil(L.Any()), nil, "Nil(Any()) accepts nil")
ok(L.Nil(L.Any()), 5, "Nil(Any()) accepts values")
ok(L.Nil(L.Any()), nil, "Nil(Any()) accepts nil")

suite:throws(function()
	L.Nil(L.String(), L.Nil())
end, "Nil with two schemas raises")
suite:throws(function()
	L.Nil(5)
end, "Nil with non-schema raises")
suite:throws(function()
	L.Nil(L.String, L.Number)
end, "Nil with two non-schemas raises")
local nilDefault = L.Nil(L.String():max(20)):default("Guest")
suite:eq(ok(nilDefault, nil, "Nil(String):default").Value, "Guest", "Nil default value")
fails(L.Nil(L.String():max(3)):default("Guest"), nil, Codes.TooLarge, "Nil default goes through checks")

-- Common methods -------------------------------------------------------------

local priced = L.Number():min(0):message("Price is bad.")
local pricedBad = fails(priced, -1, Codes.TooSmall, "message override keeps code")
suite:eq(pricedBad.Issues[1].Message, "Price is bad.", "message override changes Message")

local fieldMessage = L.Object({
	Price = L.Number():min(0):message("Price is bad."),
}):message("Parent message.")
local fieldBad = fails(fieldMessage, { Price = -1 }, Codes.TooSmall, "child message keeps own text")
suite:eq(fieldBad.Issues[1].Message, "Price is bad.", "child message is not replaced by parent")
suite:eq(fieldBad.Issues[1].Path, "Price", "child path")

local parentMissing = fails(
	L.Object({ Name = L.String() }):message("Bad object."),
	{},
	Codes.MissingField,
	"object message applies to MissingField"
)
suite:eq(parentMissing.Issues[1].Message, "Bad object.", "parent message wins for MissingField")
local fieldMissing = fails(
	L.Object({ Name = L.String():message("Name missing.") }),
	{},
	Codes.MissingField,
	"field message fallback for MissingField"
)
suite:eq(fieldMissing.Issues[1].Message, "Name missing.", "field message fallback text")

local strictMsg = L.Object({ A = L.Number() }):strict():message("Bad object.")
local unknownMsg = fails(strictMsg, { A = 1, B = 2 }, Codes.UnknownKey, "object message on unknown key")
suite:eq(unknownMsg.Issues[1].Message, "Bad object.", "object message used for own issue")
suite:eq(unknownMsg.Issues[1].Path, "B", "unknown key path")

local typeMsg = L.String():message("Need text.")
local typeBad = fails(typeMsg, 5, Codes.InvalidType, "message on type failure")
suite:eq(typeBad.Issues[1].Message, "Need text.", "type message override")

suite:throws(function()
	L.String():message(5)
end, "message needs a string")
suite:throws(function()
	L.String():describe(5)
end, "describe needs a string")

local described = L.String():describe("A display name.")
suite:check(described.Description == "A display name.", "describe stores Description")
suite:eq(described:IsValid("x"), true, "describe does not change checks")
suite:eq(L.String().Description, nil, "describe does not change old schema")

local refineSchema = L.String():refine(function(value)
	return value == "ok"
end, "Must be ok.")
ok(refineSchema, "ok", "refine passes")
local refineBad = fails(refineSchema, "no", Codes.Custom, "refine fails with Custom")
suite:eq(refineBad.Issues[1].Message, "Must be ok.", "refine message")
suite:eq(refineBad.Issues[1].Path, "", "refine path")
suite:eq(refineSchema:IsValid("no"), false, "IsValid runs refine")

local refineDefault = L.String():default("ok"):refine(function(value)
	return value == "ok"
end)
ok(refineDefault, nil, "refine sees default value")
local refineCoerce = L.Number():coerce():refine(function(value)
	return value == 5
end)
ok(refineCoerce, "5", "refine sees coerced value")
local refineStrip = L.Object({ A = L.String() }):refine(function(value)
	return value.B == nil and value.A == "x"
end)
ok(refineStrip, { A = "x", B = "stripped" }, "refine sees stripped value")

local refineNil = L.String():nullable():refine(function()
	return false
end)
suite:eq(ok(refineNil, nil, "refine does not run for nil").Value, nil, "refine nil value")

local refineRaise = L.String():refine(function()
	error("bad")
end)
fails(refineRaise, "x", Codes.Custom, "refine raise becomes Custom")
suite:check(
	pcall(function()
		refineRaise:Validate("x")
	end),
	"refine raise does not throw"
)

local orderSeen = {}
local orderSchema = L.String()
	:refine(function()
		table.insert(orderSeen, 1)
		return true
	end)
	:refine(function()
		table.insert(orderSeen, 2)
		return false
	end)
	:refine(function()
		table.insert(orderSeen, 3)
		return false
	end)
local orderResult = fails(orderSchema, "x", Codes.Custom, "refine order failure")
suite:eq(#orderResult.Issues, 2, "all failing refines are reported")
suite:eq(orderSeen[1] .. orderSeen[2] .. orderSeen[3], "123", "refines run in order")
suite:eq(orderResult.Issues[1].Message, "Value failed a custom check.", "default refine message")
suite:throws(function()
	L.String():refine(5)
end, "refine needs a function")
suite:throws(function()
	L.String():refine(function()
		return true
	end, 5)
end, "refine message must be a string")

local messageFallback = L.String():message("Custom fallback."):refine(function()
	return false
end)
fails(messageFallback, "x", Codes.Custom, "schema message fallback for refine")
suite:eq(
	messageFallback:Validate("x").Issues[1].Message,
	"Custom fallback.",
	"schema message used when refine message missing"
)

-- String ---------------------------------------------------------------------

local s = L.String()
fails(s, 5, Codes.InvalidType, "String rejects number")
ok(s, "abc", "String accepts string")

local bounds = L.String():min(2):max(4)
ok(bounds, "ab", "String min boundary")
ok(bounds, "abcd", "String max boundary")
fails(bounds, "a", Codes.TooSmall, "String too small")
fails(bounds, "abcde", Codes.TooLarge, "String too large")

local exact = L.String():length(3)
ok(exact, "abc", "String exact length")
fails(exact, "ab", Codes.WrongLength, "String wrong length")
fails(exact, "abcd", Codes.WrongLength, "String wrong length over")
suite:eq(L.String():length(2):IsValid("é"), true, "String length counts bytes")
fails(L.String():max(1), "é", Codes.TooLarge, "String max counts bytes")

suite:throws(function()
	L.String():min(-1)
end, "String negative min")
suite:throws(function()
	L.String():max("x")
end, "String max needs number")
suite:throws(function()
	L.String():min(5):max(2)
end, "String min above max")
suite:throws(function()
	L.String():max(2):min(5)
end, "String min above max reversed")
suite:throws(function()
	L.String():min(1.5)
end, "String min needs integer")
suite:throws(function()
	L.String():length(2):min(3)
end, "String min above exact length")
suite:throws(function()
	L.String():max(2):length(3)
end, "String exact above max")

local pattern = L.String():pattern("^[a-z0-9_]+$")
ok(pattern, "iron_sword", "pattern pass")
fails(pattern, "Iron Sword", Codes.PatternMismatch, "pattern fail")
suite:eq(L.String():pattern("a"):IsValid("bab"), true, "pattern matches like string.match")
suite:throws(function()
	L.String():pattern("[")
end, "bad pattern raises")
suite:throws(function()
	L.String():pattern(5)
end, "pattern needs string")

local sw = L.String():startsWith("pre"):endsWith("end"):contains("mid")
ok(sw, "premidend", "string helpers pass")
fails(L.String():startsWith("pre"), "xpre", Codes.PatternMismatch, "startsWith fail")
fails(L.String():endsWith("end"), "endx", Codes.PatternMismatch, "endsWith fail")
fails(L.String():contains("mid"), "preend", Codes.PatternMismatch, "contains fail")
ok(L.String():startsWith(""), "anything", "empty startsWith passes")
ok(L.String():endsWith(""), "anything", "empty endsWith passes")
ok(L.String():contains(""), "anything", "empty contains passes")
suite:throws(function()
	L.String():startsWith(5)
end, "startsWith needs string")

ok(L.String():ascii(), "hello\nworld", "ascii accepts control bytes")
fails(L.String():ascii(), "caf\200", Codes.InvalidFormat, "ascii rejects high byte")

local email = L.String():email()
ok(email, "ada@example.com", "email pass")
ok(email, "a@b.c", "email short domain pass")
fails(email, "ada@example", Codes.InvalidFormat, "email no dot")
fails(email, "a@@b.com", Codes.InvalidFormat, "email two at")
fails(email, "@b.com", Codes.InvalidFormat, "email no local")
fails(email, "a@.com", Codes.InvalidFormat, "email leading dot")
fails(email, "a@b.", Codes.InvalidFormat, "email trailing dot")
fails(email, "a@b..com", Codes.InvalidFormat, "email double dot")
fails(email, "a b@c.com", Codes.InvalidFormat, "email space")
fails(email, "ab.com", Codes.InvalidFormat, "email missing at")

local url = L.String():url()
ok(url, "http://example.com", "url http")
ok(url, "https://example.com/a?b=1#c", "url https path")
fails(url, "http://", Codes.InvalidFormat, "url empty host")
fails(url, "http:///path", Codes.InvalidFormat, "url slash host")
fails(url, "ftp://example.com", Codes.InvalidFormat, "url bad scheme")
fails(url, "example.com", Codes.InvalidFormat, "url missing scheme")
fails(url, "http://a b", Codes.InvalidFormat, "url space")

local uuid = L.String():uuid()
ok(uuid, "123e4567-e89b-12d3-a456-426614174000", "uuid lowercase")
ok(uuid, "123E4567-E89B-12D3-A456-426614174000", "uuid uppercase")
fails(uuid, "123e4567-e89b-12d3-a456-42661417400", Codes.InvalidFormat, "uuid short")
fails(uuid, "123e4567-e89b-12d3-a456-42661417400g", Codes.InvalidFormat, "uuid bad hex")
fails(uuid, "123e4567e89b12d3a456426614174000", Codes.InvalidFormat, "uuid missing dashes")

suite:throws(function()
	L.Number():ascii()
end, "ascii is only for String")
suite:throws(function()
	L.String():email():uuid():min(-1)
end, "string chain validates build")

-- Number ---------------------------------------------------------------------

fails(L.Number(), "5", Codes.InvalidType, "Number rejects numeric string without coerce")
fails(L.Number(), nil, Codes.InvalidType, "Number rejects nil")
fails(L.Number(), 0 / 0, Codes.NotFinite, "Number rejects NaN")
fails(L.Number(), math.huge, Codes.NotFinite, "Number rejects infinity")
fails(L.Number(), -math.huge, Codes.NotFinite, "Number rejects negative infinity")

local numMin = L.Number():min(0)
ok(numMin, 0, "min inclusive")
ok(numMin, 0.1, "min above")
fails(numMin, -0.1, Codes.TooSmall, "min below")
local numMax = L.Number():max(10)
ok(numMax, 10, "max inclusive")
fails(numMax, 10.1, Codes.TooLarge, "max above")
local numGt = L.Number():gt(0)
fails(numGt, 0, Codes.TooSmall, "gt exclusive")
ok(numGt, 0.001, "gt above")
local numLt = L.Number():lt(0)
fails(numLt, 0, Codes.TooLarge, "lt exclusive")
ok(numLt, -0.001, "lt below")
local between = L.Number():between(1, 3)
ok(between, 1, "between low inclusive")
ok(between, 3, "between high inclusive")
fails(between, 0.99, Codes.TooSmall, "between too small")
fails(between, 3.01, Codes.TooLarge, "between too large")
local positive = L.Number():positive()
fails(positive, 0, Codes.TooSmall, "positive excludes zero")
ok(positive, 1, "positive passes")
local negative = L.Number():negative()
fails(negative, 0, Codes.TooLarge, "negative excludes zero")
ok(negative, -1, "negative passes")
fails(L.Number():int(), 1.5, Codes.NotInteger, "Number:int rejects fraction")
ok(L.Number():int(), 2, "Number:int accepts whole")

local coerceNum = L.Number():coerce()
suite:eq(ok(coerceNum, "12", "coerce numeric string").Value, 12, "coerced number value")
suite:eq(ok(coerceNum, "3.5", "coerce decimal string").Value, 3.5, "coerced decimal value")
fails(coerceNum, "abc", Codes.InvalidType, "coerce leaves bad string")
fails(coerceNum, "nan", Codes.NotFinite, "coerce then NotFinite NaN")
fails(coerceNum, "inf", Codes.NotFinite, "coerce then NotFinite infinity")
fails(coerceNum, true, Codes.InvalidType, "coerce leaves boolean")
ok(L.Number():coerce():min(5):max(10), "7", "coerce then bounds pass")

suite:throws(function()
	L.Number():min(5):max(2)
end, "Number min above max")
suite:throws(function()
	L.Number():max(2):min(5)
end, "Number min above max reversed")
suite:throws(function()
	L.Number():gt(5):lt(5)
end, "Number empty exclusive range")
suite:throws(function()
	L.Number():between(3, 1)
end, "between low above high")
suite:throws(function()
	L.Number():min("x")
end, "Number min needs number")
suite:throws(function()
	L.Number():min(0 / 0)
end, "Number min needs finite")
suite:throws(function()
	L.Number():multipleOf(2)
end, "multipleOf only Integer")
suite:throws(function()
	L.Integer():pattern("x")
end, "pattern only String")
suite:throws(function()
	L.Number():length(2)
end, "length not Number")
suite:throws(function()
	L.String():int()
end, "int only Number/Integer")

-- Integer --------------------------------------------------------------------

fails(L.Integer(), 1.5, Codes.NotInteger, "Integer rejects fraction")
ok(L.Integer(), 5, "Integer accepts whole")
fails(L.Integer(), 0 / 0, Codes.NotFinite, "Integer rejects NaN")
local mult = L.Integer():multipleOf(3)
ok(mult, 9, "multipleOf pass")
ok(mult, 0, "multipleOf zero pass")
fails(mult, 10, Codes.NotMultiple, "multipleOf fail")
fails(mult, 9.5, Codes.NotInteger, "Integer before multipleOf")
local coerceInt = L.Integer():coerce()
suite:eq(ok(coerceInt, "4", "Integer coerce").Value, 4, "Integer coerce value")
fails(coerceInt, "4.5", Codes.NotInteger, "Integer coerce fraction")

suite:throws(function()
	L.Integer():multipleOf(0)
end, "multipleOf zero")
suite:throws(function()
	L.Integer():multipleOf(-2)
end, "multipleOf negative")
suite:throws(function()
	L.Integer():multipleOf(1.5)
end, "multipleOf fraction")
suite:throws(function()
	L.Integer():multipleOf("2")
end, "multipleOf needs number")
suite:throws(function()
	L.Boolean():positive()
end, "positive only numbers")

-- Boolean --------------------------------------------------------------------

fails(L.Boolean(), 1, Codes.InvalidType, "Boolean rejects number")
ok(L.Boolean(), true, "Boolean true")
ok(L.Boolean(), false, "Boolean false")
local coerceBool = L.Boolean():coerce()
suite:eq(ok(coerceBool, "true", "Boolean coerce true string").Value, true, "coerce true string")
suite:eq(ok(coerceBool, "false", "Boolean coerce false string").Value, false, "coerce false string")
suite:eq(ok(coerceBool, 1, "Boolean coerce 1").Value, true, "coerce 1")
suite:eq(ok(coerceBool, 0, "Boolean coerce 0").Value, false, "coerce 0")
fails(coerceBool, "1", Codes.InvalidType, "Boolean coerce leaves '1' string")
fails(coerceBool, "yes", Codes.InvalidType, "Boolean coerce leaves bad string")
fails(coerceBool, 2, Codes.InvalidType, "Boolean coerce leaves 2")
fails(coerceBool, nil, Codes.InvalidType, "Boolean coerce leaves nil")

-- Any, Func, Thread, Literal, Choice, Buffer, DataType ----------------------

ok(L.Func(), function() end, "Func accepts function")
fails(L.Func(), 5, Codes.InvalidType, "Func rejects number")
local thread = coroutine.create(function() end)
ok(L.Thread(), thread, "Thread accepts thread")
fails(L.Thread(), function() end, Codes.InvalidType, "Thread rejects function")

local lit = L.Literal("Coins")
ok(lit, "Coins", "Literal pass")
fails(lit, "Gems", Codes.NoMatch, "Literal mismatch")
fails(lit, 1, Codes.NoMatch, "Literal wrong type still NoMatch")
fails(lit, nil, Codes.NoMatch, "Literal nothing matches nil")
ok(L.Literal(1), 1, "Literal number")
ok(L.Literal(false), false, "Literal false")
suite:eq(L.Literal(false):IsValid(0), false, "Literal false does not match 0")
suite:throws(function()
	L.Literal(nil)
end, "Literal nil raises")
suite:throws(function()
	L.Literal(0 / 0)
end, "Literal NaN raises")

local choice = L.Choice("Weapon", "Tool", "Armor")
ok(choice, "Tool", "Choice pass")
fails(choice, "Potion", Codes.NoMatch, "Choice fail")
fails(choice, nil, Codes.NoMatch, "Choice nil NoMatch")
local numChoice = L.Choice(1, 2)
ok(numChoice, 1, "Choice number pass")
fails(numChoice, 3, Codes.NoMatch, "Choice number fail")
fails(numChoice, "1", Codes.NoMatch, "Choice number rejects string")
ok(L.Choice(false), false, "Choice false passes")
fails(L.Choice(false), 0, Codes.NoMatch, "Choice false rejects 0")
suite:throws(function()
	L.Choice()
end, "empty Choice raises")
suite:throws(function()
	L.Choice("a", nil)
end, "nil Choice value raises")
suite:throws(function()
	L.Choice(0 / 0)
end, "NaN Choice value raises")

local buf = L.Buffer()
fails(buf, "abc", Codes.InvalidType, "Buffer rejects string")
ok(buf, buffer.fromstring("ok"), "Buffer accepts buffer")
local bufBounds = L.Buffer():min(2):max(4)
ok(bufBounds, buffer.fromstring("ab"), "Buffer min boundary")
ok(bufBounds, buffer.fromstring("abcd"), "Buffer max boundary")
fails(bufBounds, buffer.fromstring("a"), Codes.TooSmall, "Buffer too small")
fails(bufBounds, buffer.fromstring("abcde"), Codes.TooLarge, "Buffer too large")
local bufExact = L.Buffer():length(3)
ok(bufExact, buffer.fromstring("abc"), "Buffer exact length")
fails(bufExact, buffer.fromstring("ab"), Codes.WrongLength, "Buffer wrong length")
suite:throws(function()
	L.Buffer():length(-1)
end, "Buffer negative length")
suite:throws(function()
	L.Buffer():min(4):max(2)
end, "Buffer min above max")

local dtString = L.DataType("string")
ok(dtString, "x", "DataType string pass")
fails(dtString, 5, Codes.InvalidType, "DataType string fail")
ok(L.DataType("number"), 5, "DataType number pass")
ok(L.DataType("table"), {}, "DataType table pass")
ok(L.DataType("function"), function() end, "DataType function pass")
fails(L.DataType("userdata"), "x", Codes.InvalidType, "DataType userdata fail")
local vectorValue = vector.create(1, 2, 3)
ok(L.DataType("vector"), vectorValue, "DataType vector pass")
fails(L.DataType("vector"), { x = 1, y = 2, z = 3 }, Codes.InvalidType, "DataType vector rejects table")
fails(L.DataType("definitelyNotAType"), "x", Codes.InvalidType, "DataType unknown name fails")
local unknownResult = L.DataType("definitelyNotAType"):Validate(5)
suite:eq(unknownResult.OK, false, "DataType unknown name does not raise")
suite:throws(function()
	L.DataType("")
end, "DataType empty name raises")
suite:throws(function()
	L.DataType(5)
end, "DataType needs string")
suite:throws(function()
	L.DataType("string"):min(1)
end, "DataType has no min")

assert(suite:report())
