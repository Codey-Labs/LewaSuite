local Harness = require("./harness")
local L = Harness.LoadMain()
local Codes = L.Enums.Codes

local suite = Harness.suite("tables")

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

local function hasIssue(result, path, code, label)
	if result.OK then
		suite:fail((label or "hasIssue") .. ": result passed")
		return
	end
	for _, issue in ipairs(result.Issues) do
		if issue.Path == path and issue.Code == code then
			suite.passed += 1
			return
		end
	end
	local parts = {}
	for _, issue in ipairs(result.Issues) do
		table.insert(parts, issue.Path .. ":" .. tostring(issue.Code))
	end
	suite:fail(
		string.format(
			"%s: no issue with path %q and code %s (got %s)",
			label or "hasIssue",
			path,
			tostring(code),
			table.concat(parts, ", ")
		)
	)
end

local function copy(value)
	if type(value) ~= "table" then
		return value
	end
	local out = {}
	for k, v in pairs(value) do
		out[k] = copy(v)
	end
	return out
end

-- Object basics --------------------------------------------------------------

local Person = L.Object({
	Name = L.String():min(1),
	Age = L.Integer():min(0):default(0),
	Note = L.Nil(L.String()),
})

local input = { Name = "Ada" }
local personResult = ok(Person, input, "Object valid")
suite:eq(personResult.Value.Name, "Ada", "Object output name")
suite:eq(personResult.Value.Age, 0, "Object default fills output")
suite:eq(personResult.Value.Note, nil, "Object nullable field stays nil")
suite:eq(input.Age, nil, "Object validation does not mutate input")
suite:check(personResult.Value ~= input, "Object output copies when default adds a field")

local identitySchema = L.Object({ A = L.String(), B = L.Number() })
local identityInput = { A = "x", B = 1 }
local identityResult = ok(identitySchema, identityInput, "Object unchanged")
suite:check(identityResult.Value == identityInput, "Object returns the input when unchanged")

fails(identitySchema, "not a table", Codes.InvalidType, "Object rejects non-table")
fails(identitySchema, nil, Codes.InvalidType, "Object rejects nil")
local missing = fails(identitySchema, { A = "x" }, Codes.MissingField, "Object missing field")
suite:eq(missing.Issues[1].Path, "B", "MissingField path")
suite:eq(missing.Issues[1].Message, "B is required.", "MissingField message")

local missingMany = fails(identitySchema, {}, Codes.MissingField, "Object missing all")
suite:eq(#missingMany.Issues, 2, "MissingField reports every required field")
hasIssue(missingMany, "A", Codes.MissingField, "missing A")
hasIssue(missingMany, "B", Codes.MissingField, "missing B")

local nested = L.Object({
	Owner = L.Object({
		Name = L.String():min(1),
	}),
})
local nestedBad = fails(nested, { Owner = { Name = "" } }, Codes.TooSmall, "nested field failure")
suite:eq(nestedBad.Issues[1].Path, "Owner.Name", "nested path")
suite:eq(nestedBad.Issues[1].Message, "Name must be at least 1 byte.", "nested field message")

local coercedField = L.Object({ Count = L.Number():coerce() })
local coerceInput = { Count = "5" }
local coercedResult = ok(coercedField, coerceInput, "field coerce")
suite:eq(coercedResult.Value.Count, 5, "field coerce value")
suite:eq(coerceInput.Count, "5", "field coerce does not mutate input")
suite:check(coercedResult.Value ~= coerceInput, "field coerce copies")

local fieldMessage = L.Object({ Name = L.String():min(1):message("Name is too short.") })
local fieldMessageResult = fails(fieldMessage, { Name = "" }, Codes.TooSmall, "field message")
suite:eq(fieldMessageResult.Issues[1].Message, "Name is too short.", "field message text")

-- Object unknown-key modes ---------------------------------------------------

local extraInput = { Name = "Ada", Extra = "unknown" }
local stripResult = ok(Person, extraInput, "strip default removes unknown")
suite:eq(stripResult.Value.Extra, nil, "strip output omits extra")
suite:eq(extraInput.Extra, "unknown", "strip does not mutate input")
suite:eq(Person:Validate({ Name = "Ada", Extra = 1 }).Issues, nil, "strip has no extra issue")

local strictPerson = Person:strict()
local strictResult = fails(strictPerson, extraInput, Codes.UnknownKey, "strict reports extra")
suite:eq(strictResult.Issues[1].Path, "Extra", "strict extra path")
suite:eq(strictResult.Issues[1].Message, "Extra is not an allowed field.", "strict extra message")
suite:eq(extraInput.Extra, "unknown", "strict does not mutate input")

local strictMulti = fails(identitySchema:strict(), { A = "x", B = 1, C = true, D = 2 }, Codes.UnknownKey, "strict many")
suite:eq(#strictMulti.Issues, 2, "strict reports each extra key")
hasIssue(strictMulti, "C", Codes.UnknownKey, "strict C")
hasIssue(strictMulti, "D", Codes.UnknownKey, "strict D")

local passInput = { A = "x", B = 1, Extra = true }
local passResult = ok(identitySchema:passthrough(), passInput, "passthrough keeps extra")
suite:eq(passResult.Value.Extra, true, "passthrough extra value")
suite:check(passResult.Value == passInput, "passthrough returns input when unchanged")

local catchall = L.Object({ Name = L.String() }):catchall(L.String():min(2))
local catchOk = { Name = "Ada", Tag = "ok" }
local catchResult = ok(catchall, catchOk, "catchall valid")
suite:eq(catchResult.Value.Tag, "ok", "catchall keeps unknown")
local catchBad = fails(catchall, { Name = "Ada", Tag = "x" }, Codes.TooSmall, "catchall checks unknown")
suite:eq(catchBad.Issues[1].Path, "Tag", "catchall issue path")

local catchCoerce = L.Object({ Name = L.String() }):catchall(L.Number():coerce())
local catchCoerceResult = ok(catchCoerce, { Name = "Ada", Rank = "5" }, "catchall coerce")
suite:eq(catchCoerceResult.Value.Rank, 5, "catchall transformed value")

local modeSwitch = L.Object({ A = L.String() }):strict():passthrough()
ok(modeSwitch, { A = "x", Extra = 1 }, "mode can be switched")
fails(Person:catchall(L.Number()), { Name = "Ada", Extra = "no" }, Codes.InvalidType, "catchall type failure")

-- Object pick, omit, partial, required, extend, merge ------------------------

local picked = Person:pick("Name")
local pickResult = ok(picked, { Name = "Ada", Age = 99 }, "pick keeps named")
suite:eq(pickResult.Value.Age, nil, "pick strips unpicked")
suite:eq(pickResult.Value.Name, "Ada", "pick keeps field")
ok(Person, { Name = "Ada" }, "pick does not change old schema")
ok(Person:pick(), { Name = "Ada" }, "pick with no names strips everything")

local omitted = Person:omit("Age")
local omitResult = ok(omitted, { Name = "Ada", Age = 99 }, "omit removes field")
suite:eq(omitResult.Value.Age, nil, "omit output omits field")
ok(Person, { Name = "Ada" }, "omit does not change old schema")

suite:throws(function()
	Person:pick("Missing")
end, "pick unknown field raises")
suite:throws(function()
	Person:pick(5)
end, "pick non-string raises")
suite:throws(function()
	Person:omit("Missing")
end, "omit unknown field raises")
suite:throws(function()
	Person:omit(5)
end, "omit non-string raises")

local partial = identitySchema:partial()
local partialResult = ok(partial, {}, "partial accepts empty object")
suite:eq(partialResult.Value, partialResult.Value, "partial result exists")
ok(partial, { A = "x" }, "partial accepts one field")
fails(partial, { A = 5 }, Codes.InvalidType, "partial still checks present fields")
fails(identitySchema, {}, Codes.MissingField, "partial does not change old schema")

local requiredObj = L.Object({
	Name = L.String():nullable(),
	Age = L.Integer():default(1),
}):required()
fails(requiredObj, {}, Codes.MissingField, "required restores missing field")
local requiredDefault = fails(requiredObj, { Age = 1 }, Codes.MissingField, "required with other default")
suite:eq(requiredDefault.Issues[1].Path, "Name", "required missing path")
ok(requiredObj, { Name = "Ada" }, "required accepts value")
fails(requiredObj, { Name = 5 }, Codes.InvalidType, "required still checks type")

local requiredUnion = L.Object({ Value = L.Union(L.String(), L.Nil()) }):required()
fails(requiredUnion, {}, Codes.MissingField, "required removes nil union branch")
fails(requiredUnion, { Value = nil }, Codes.MissingField, "required rejects explicit nil union field")
ok(requiredUnion, { Value = "x" }, "required union string passes")

local requiredLazy = L.Object({ Value = L.Lazy(function()
	return L.String():nullable()
end) }):required()
fails(requiredLazy, {}, Codes.MissingField, "required removes lazy nil acceptance")
ok(requiredLazy, { Value = "x" }, "required lazy value passes")
local RequiredTree
RequiredTree = L.Object({
	Name = L.String(),
	Next = L.Lazy(function()
		return RequiredTree
	end):nullable(),
}):required()
suite:check(RequiredTree ~= nil, "required does not resolve a self-referencing Lazy")
local treeMissing = fails(RequiredTree, { Name = "root" }, Codes.MissingField, "required Lazy tree field missing")
suite:eq(treeMissing.Issues[1].Path, "Next", "required Lazy tree path")

local extended = identitySchema:extend({
	C = L.Boolean():default(false),
	B = L.String(), -- replace B
})
local extendResult = ok(extended, { A = "x", B = "now text" }, "extend adds and replaces")
suite:eq(extendResult.Value.B, "now text", "extend replaced field")
suite:eq(extendResult.Value.C, false, "extend added default field")
fails(extended, { A = "x", B = 5 }, Codes.InvalidType, "extend replacement type checked")
ok(identitySchema, { A = "x", B = 1 }, "extend does not change old schema")

suite:throws(function()
	identitySchema:extend({ C = L.String })
end, "extend non-schema field raises")
suite:throws(function()
	identitySchema:extend(5)
end, "extend non-table raises")
suite:throws(function()
	identitySchema:extend({ [5] = L.String() })
end, "extend non-string field name raises")

local merged = L.Object({ A = L.String(), Shared = L.Number() })
	:strict()
	:merge(L.Object({ Shared = L.String(), B = L.Number():default(2) }))
local mergeResult = ok(merged, { A = "x", Shared = "text" }, "merge joins fields")
suite:eq(mergeResult.Value.Shared, "text", "merge other field replaces")
suite:eq(mergeResult.Value.B, 2, "merge other default")
fails(merged, { A = "x", Shared = "text", Extra = 1 }, Codes.UnknownKey, "merge keeps called schema mode")
fails(merged, { A = "x", Shared = 5 }, Codes.InvalidType, "merge replacement type checked")

suite:throws(function()
	identitySchema:merge(L.String())
end, "merge needs Object")
suite:throws(function()
	identitySchema:merge(L.String)
end, "merge non-schema raises")

suite:throws(function()
	L.Object({ Name = L.String })
end, "Object field must be schema")
suite:throws(function()
	L.Object({ [1] = L.String() })
end, "Object field name must be string")
suite:throws(function()
	L.Object("bad")
end, "Object fields must be table")
suite:throws(function()
	identitySchema:catchall(L.String)
end, "catchall needs schema")

-- Array ----------------------------------------------------------------------

local list = L.Array(L.String():max(24))
local listInput = { "a", "b" }
local listResult = ok(list, listInput, "Array valid")
suite:check(listResult.Value == listInput, "Array returns input when unchanged")
fails(list, "x", Codes.InvalidType, "Array rejects non-table")
fails(list, { "ok", 5 }, Codes.InvalidType, "Array checks item type")
local listBad = fails(list, { "a", "b", string.rep("x", 25) }, Codes.TooLarge, "Array item rule")
suite:eq(listBad.Issues[1].Path, "[3]", "Array item path")
suite:eq(listBad.Issues[1].Message, "Value must be at most 24 bytes.", "Array item message")

fails(L.Array(L.String()), { [1] = "a", [3] = "c" }, Codes.NotDense, "Array gap is NotDense")
fails(L.Array(L.String()), { ["a"] = "x" }, Codes.NotDense, "Array string key is NotDense")
fails(L.Array(L.String()), { [0] = "x" }, Codes.NotDense, "Array zero key is NotDense")
fails(L.Array(L.String()), { [1.5] = "x" }, Codes.NotDense, "Array fraction key is NotDense")
ok(L.Array(L.String()), {}, "Array empty is dense")
ok(L.Array(L.String()), { [1] = "a", [2] = "b" }, "Array numeric keys dense")

local bounded = L.Array(L.String()):min(1):max(2)
ok(bounded, { "a" }, "Array min boundary")
ok(bounded, { "a", "b" }, "Array max boundary")
fails(bounded, {}, Codes.TooSmall, "Array too small")
fails(bounded, { "a", "b", "c" }, Codes.TooLarge, "Array too large")
local exactList = L.Array(L.String()):length(2)
ok(exactList, { "a", "b" }, "Array exact length")
fails(exactList, { "a" }, Codes.WrongLength, "Array wrong length")

suite:throws(function()
	L.Array(L.String):IsValid({})
end, "Array(String) raises build error")
suite:throws(function()
	L.Array(L.String()):min(-1)
end, "Array negative min")
suite:throws(function()
	L.Array(L.String()):min(3):max(2)
end, "Array min above max")
suite:throws(function()
	L.Array(L.String()):length(-1)
end, "Array negative length")

local uniq = L.Array(L.String()):unique()
ok(uniq, { "a", "b" }, "unique passes")
local uniqBad = fails(uniq, { "a", "b", "a" }, Codes.NotUnique, "unique fails")
suite:eq(uniqBad.Issues[1].Path, "", "unique issue path")
suite:eq(uniqBad.Issues[1].Message, "Value must not contain duplicate items.", "unique message")
local tableA = {}
local tableB = {}
ok(L.Array(L.Any()):unique(), { tableA, tableB }, "unique compares tables by identity")
fails(L.Array(L.Any()):unique(), { tableA, tableA }, Codes.NotUnique, "unique detects same table")
local nan = 0 / 0
ok(L.Array(L.Any()):unique(), { nan, nan }, "unique tolerates NaN values")
local eqMeta = {
	__eq = function()
		return true
	end,
}
local eqA = setmetatable({}, eqMeta)
local eqB = setmetatable({}, eqMeta)
fails(L.Array(L.Any()):unique(), { eqA, eqB }, Codes.NotUnique, "unique compares tables with ==")

local coerceList = L.Array(L.Number():coerce())
local coerceListInput = { "1", "2" }
local coerceListResult = ok(coerceList, coerceListInput, "Array coerce items")
suite:deepEq(coerceListResult.Value, { 1, 2 }, "Array coerced output")
suite:deepEq(coerceListInput, { "1", "2" }, "Array coerce does not mutate input")
suite:check(coerceListResult.Value ~= coerceListInput, "Array coerce copies")
fails(L.Array(L.Number():coerce()):unique(), { "1", 1 }, Codes.NotUnique, "unique compares transformed items")

-- Tuple ----------------------------------------------------------------------

local pair = L.Tuple(L.String(), L.Number())
local pairInput = { "a", 1 }
local pairResult = ok(pair, pairInput, "Tuple valid")
suite:check(pairResult.Value == pairInput, "Tuple returns input when unchanged")
fails(pair, "x", Codes.InvalidType, "Tuple rejects non-table")
fails(pair, { "a", "b" }, Codes.InvalidType, "Tuple checks position type")
suite:eq(pair:Validate({ "a", "b" }).Issues[1].Path, "[2]", "Tuple position path")
fails(pair, { "a" }, Codes.MissingField, "Tuple missing fixed item")
suite:eq(pair:Validate({ "a" }).Issues[1].Path, "[2]", "Tuple missing path")
fails(pair, { "a", 1, true }, Codes.TooLarge, "Tuple extra item")
fails(pair, { [1] = "a", [3] = 1 }, Codes.NotDense, "Tuple gap is NotDense")
ok(L.Tuple(), {}, "empty Tuple accepts empty table")
fails(L.Tuple(), { 1 }, Codes.TooLarge, "empty Tuple rejects item")

local restPair = L.Tuple(L.String(), L.Number()):rest(L.Boolean())
ok(restPair, { "a", 1 }, "Tuple rest optional")
ok(restPair, { "a", 1, true, false }, "Tuple rest items pass")
fails(restPair, { "a", 1, "x" }, Codes.InvalidType, "Tuple rest checks type")
suite:eq(restPair:Validate({ "a", 1, "x" }).Issues[1].Path, "[3]", "Tuple rest path")
fails(restPair, { "a" }, Codes.MissingField, "Tuple rest still needs fixed items")
fails(restPair, { "a", 1, [3] = true, [5] = false }, Codes.NotDense, "Tuple rest needs density")

local defaultTuple = L.Tuple(L.String(), L.String():default("x"))
local defaultTupleInput = { "a" }
local defaultTupleResult = ok(defaultTuple, defaultTupleInput, "Tuple default fills missing position")
suite:deepEq(defaultTupleResult.Value, { "a", "x" }, "Tuple default output")
suite:eq(defaultTupleInput[2], nil, "Tuple default does not mutate input")
ok(L.Tuple(L.String(), L.String():nullable()), { "a" }, "Tuple nullable missing position passes")

local restCoerce = L.Tuple(L.Number()):rest(L.Number():coerce())
local restCoerceResult = ok(restCoerce, { 1, "2", "3" }, "Tuple rest coerce")
suite:deepEq(restCoerceResult.Value, { 1, 2, 3 }, "Tuple rest coerce output")

suite:throws(function()
	L.Tuple(L.String, L.Number)
end, "Tuple non-schema raises")
suite:throws(function()
	L.Tuple(L.String()):rest(L.Number)
end, "Tuple rest non-schema raises")
suite:throws(function()
	L.Array(L.String()):rest(L.Number())
end, "rest only Tuple")

-- Dictionary ----------------------------------------------------------------

local prices = L.Dictionary(L.String(), L.Number())
local priceInput = { Sword = 10, Shield = 5 }
local priceResult = ok(prices, priceInput, "Dictionary valid")
suite:check(priceResult.Value == priceInput, "Dictionary returns input when unchanged")
fails(prices, "x", Codes.InvalidType, "Dictionary rejects non-table")
local valueBad = fails(prices, { Sword = "lots" }, Codes.InvalidType, "Dictionary checks value")
suite:eq(valueBad.Issues[1].Path, '["Sword"]', "Dictionary value path")
local keyBad = fails(prices, { [1] = 10 }, Codes.InvalidType, "Dictionary checks key")
suite:eq(keyBad.Issues[1].Path, "[1]", "Dictionary key path")
ok(L.Dictionary(L.Number(), L.String()), { [1] = "a" }, "Number key valid")
fails(L.Dictionary(L.Number(), L.String()), { ["x"] = "a" }, Codes.InvalidType, "Number key rejects string")
fails(L.Dictionary(L.Integer(), L.String()), { [1.5] = "a" }, Codes.NotInteger, "Integer key rejects fraction")
ok(L.Dictionary(L.Boolean(), L.String()), { [true] = "a", [false] = "b" }, "Boolean keys valid")
ok(L.Dictionary(L.Literal("id"), L.String()), { id = "a" }, "Literal key valid")
fails(L.Dictionary(L.Literal("id"), L.String()), { other = "a" }, Codes.NoMatch, "Literal key mismatch")
ok(L.Dictionary(L.Choice("a", "b"), L.Number()), { a = 1, b = 2 }, "Choice keys valid")
fails(L.Dictionary(L.Choice("a", "b"), L.Number()), { c = 1 }, Codes.NoMatch, "Choice key mismatch")
local unionKeys = L.Dictionary(L.Union(L.String(), L.Integer()), L.Boolean())
ok(unionKeys, { name = true, [2] = false }, "Union keys valid")
fails(unionKeys, { [true] = true }, Codes.NoMatch, "Union keys mismatch")

suite:throws(function()
	L.Dictionary(L.Object({ A = L.String() }), L.String())
end, "Object key rejected")
suite:throws(function()
	L.Dictionary(L.Array(L.String()), L.String())
end, "Array key rejected")
suite:throws(function()
	L.Dictionary(L.Any(), L.String())
end, "Any key rejected")
suite:throws(function()
	L.Dictionary(L.Nil(), L.String())
end, "Nil key rejected")
suite:throws(function()
	L.Dictionary(L.Union(L.String(), L.Object({})), L.String())
end, "Union bad key branch rejected")
suite:throws(function()
	L.Dictionary(L.String, L.String())
end, "Dictionary non-schema key rejected")
suite:throws(function()
	L.Dictionary(L.String(), L.String)
end, "Dictionary non-schema value rejected")

local dictBounds = L.Dictionary(L.String(), L.Number()):min(1):max(2)
ok(dictBounds, { A = 1 }, "Dictionary min boundary")
ok(dictBounds, { A = 1, B = 2 }, "Dictionary max boundary")
fails(dictBounds, {}, Codes.TooSmall, "Dictionary too small")
fails(dictBounds, { A = 1, B = 2, C = 3 }, Codes.TooLarge, "Dictionary too large")
local dictExact = L.Dictionary(L.String(), L.Number()):length(2)
ok(dictExact, { A = 1, B = 2 }, "Dictionary exact length")
fails(dictExact, { A = 1 }, Codes.WrongLength, "Dictionary wrong length")
suite:throws(function()
	L.Dictionary(L.String(), L.Number()):min(2):max(1)
end, "Dictionary min above max")
suite:throws(function()
	L.Dictionary(L.String(), L.Number()):min(-1)
end, "Dictionary negative min")

local pricedObject = L.Object({
	Prices = L.Dictionary(L.String(), L.Number()),
})
local pricedBad = fails(pricedObject, { Prices = { Sword = "x" } }, Codes.InvalidType, "nested dictionary failure")
suite:eq(pricedBad.Issues[1].Path, 'Prices["Sword"]', "nested dictionary path")

local dictCoerce = L.Dictionary(L.Number():coerce(), L.Number():coerce())
local dictCoerceInput = { ["1"] = "2" }
local dictCoerceResult = ok(dictCoerce, dictCoerceInput, "Dictionary key and value coerce")
suite:eq(dictCoerceResult.Value[1], 2, "Dictionary coerced key and value")
suite:eq(dictCoerceInput["1"], "2", "Dictionary coerce does not mutate input")
suite:eq(dictCoerceInput[1], nil, "Dictionary input has no coerced key")
suite:eq(dictCoerceResult.Value["1"], nil, "Dictionary output drops string key")

local escapedKey = L.Dictionary(L.String(), L.Number())
local escapedBad = escapedKey:Validate({ ['a"b'] = "x" })
suite:eq(escapedBad.OK, false, "escaped key fails value")
suite:eq(escapedBad.Issues[1].Path, '["a\\"b"]', "escaped dictionary key path")

-- Union ----------------------------------------------------------------------

local scalar = L.Union(L.String(), L.Number())
suite:eq(ok(scalar, "a", "Union string").Value, "a", "Union string value")
suite:eq(ok(scalar, 5, "Union number").Value, 5, "Union number value")
local unionBad = fails(scalar, true, Codes.NoMatch, "Union no match")
suite:eq(#unionBad.Issues, 1, "Union reports one NoMatch issue")
suite:eq(unionBad.Issues[1].Path, "", "Union issue path")
suite:eq(unionBad.Issues[1].Message, "Value does not match any allowed type.", "Union message")

local ordered = L.Union(L.String(), L.Number():coerce())
suite:eq(ok(ordered, "5", "Union branch order first").Value, "5", "first branch wins")
local ordered2 = L.Union(L.Number():coerce(), L.String())
suite:eq(ok(ordered2, "5", "Union branch order coerce").Value, 5, "first coercing branch wins")

local unionStrip = L.Object({ A = L.String() })
local unionObj = L.Union(unionStrip, L.Number())
local unionStripResult = ok(unionObj, { A = "x", Extra = 1 }, "Union branch transforms")
suite:eq(unionStripResult.Value.A, "x", "Union branch output kept")
suite:eq(unionStripResult.Value.Extra, nil, "Union branch strips extra")

local unionNil = L.Union(L.String(), L.Nil())
suite:eq(ok(unionNil, nil, "Union with Nil accepts nil").Value, nil, "Union nil value")
fails(unionNil, 5, Codes.NoMatch, "Union with Nil rejects number")
ok(L.Union(L.String():nullable(), L.Number()), nil, "Union nullable branch accepts nil")
suite:throws(function()
	L.Union()
end, "empty Union raises")
suite:throws(function()
	L.Union(L.String, L.Number())
end, "Union non-schema raises")

local Reward = L.Union(
	L.Object({
		Kind = L.Literal("Coins"),
		Amount = L.Integer():min(1),
	}),
	L.Object({
		Kind = L.Literal("Item"),
		ItemId = L.String():min(1),
		Count = L.Integer():min(1):default(1),
	})
):discriminated("Kind")

suite:eq(ok(Reward, { Kind = "Coins", Amount = 50 }, "discriminated Coins").Value.Amount, 50, "Coins amount")
local rewardItem = ok(Reward, { Kind = "Item", ItemId = "sword" }, "discriminated Item default")
suite:eq(rewardItem.Value.Count, 1, "Item default count")
local rewardBad = fails(Reward, { Kind = "Item", ItemId = "" }, Codes.TooSmall, "discriminated branch issue")
suite:eq(rewardBad.Issues[1].Path, "ItemId", "discriminated issue path")
fails(Reward, { Kind = "Other" }, Codes.NoMatch, "discriminated unknown tag")
fails(Reward, {}, Codes.NoMatch, "discriminated missing tag")
fails(Reward, "x", Codes.NoMatch, "discriminated non-table")
fails(Reward, { Kind = 5 }, Codes.NoMatch, "discriminated non-matching tag type")

local Tagged = L.Union(
	L.Object({ Kind = L.Choice("A", "B"), Value = L.String() }),
	L.Object({ Kind = L.Literal("C"), Count = L.Number() })
):discriminated("Kind")
ok(Tagged, { Kind = "A", Value = "x" }, "discriminated Choice A")
ok(Tagged, { Kind = "B", Value = "y" }, "discriminated Choice B")
ok(Tagged, { Kind = "C", Count = 1 }, "discriminated Choice C")
fails(Tagged, { Kind = "D", Value = "x" }, Codes.NoMatch, "discriminated Choice wrong tag")

suite:throws(function()
	L.Union(L.String(), L.Object({ Kind = L.Literal("A") })):discriminated("Kind")
end, "discriminated non-object branch throws")
suite:throws(function()
	L.Union(L.Object({ Other = L.Literal("A") })):discriminated("Kind")
end, "discriminated missing tag field throws")
suite:throws(function()
	L.Union(L.Object({ Kind = L.String() })):discriminated("Kind")
end, "discriminated non-Literal tag throws")
suite:throws(function()
	L.Union(L.Object({ Kind = L.Literal("A"):nullable() })):discriminated("Kind")
end, "discriminated nullable tag throws")
suite:throws(function()
	L.Union(L.Object({ Kind = L.Literal("A") }), L.Object({ Kind = L.Literal("A") })):discriminated("Kind")
end, "discriminated duplicate tag throws")
suite:throws(function()
	L.String():discriminated("Kind")
end, "discriminated only Union")
suite:throws(function()
	Reward:discriminated("")
end, "discriminated empty field throws")

-- Intersection ---------------------------------------------------------------

local both = L.Intersection(
	L.Object({ Id = L.String(), Name = L.String(), Shared = L.String() }),
	L.Object({ Shared = L.String(), Extra = L.Integer():default(1) })
)
local bothResult = ok(both, { Id = "x", Name = "y", Shared = "a", Unknown = true }, "Intersection objects")
suite:deepEq(bothResult.Value, { Id = "x", Name = "y", Shared = "a", Extra = 1 }, "Intersection merges tables")

local mergeOrder = L.Intersection(
	L.Object({ X = L.String():default("a"), A = L.String():default("a") }),
	L.Object({ X = L.String():default("b"), B = L.String():default("b") })
)
local mergeOrderResult = ok(mergeOrder, {}, "Intersection merge defaults")
suite:eq(mergeOrderResult.Value.X, "b", "Intersection later table overwrites")
suite:eq(mergeOrderResult.Value.A, "a", "Intersection keeps earlier field")
suite:eq(mergeOrderResult.Value.B, "b", "Intersection keeps later field")

local lastValue = L.Intersection(L.Literal("x"), L.String())
suite:eq(ok(lastValue, "x", "Intersection non-table passes").Value, "x", "Intersection last output")
local numbers = L.Intersection(L.Number(), L.Number():min(0))
suite:eq(ok(numbers, 5, "Intersection numbers").Value, 5, "Intersection number output")
local interBad = L.Intersection(L.String(), L.Number())
local interResult = fails(interBad, "x", Codes.InvalidType, "Intersection failing branch")
suite:eq(#interResult.Issues, 1, "Intersection reports failing branch issue")
local interBothBad = fails(L.Intersection(L.Number(), L.String()), true, Codes.InvalidType, "Intersection both fail")
suite:eq(#interBothBad.Issues, 2, "Intersection collects every failing branch")

local interInput = { Id = "x", Name = "y", Shared = "a" }
local interInputCopy = copy(interInput)
ok(both, interInput, "Intersection valid copy check")
suite:deepEq(interInput, interInputCopy, "Intersection does not mutate input")

suite:throws(function()
	L.Intersection()
end, "empty Intersection raises")
suite:throws(function()
	L.Intersection(L.String, L.Number)
end, "Intersection non-schema raises")

-- Lazy -----------------------------------------------------------------------

local lazyCalls = 0
local lazyString = L.Lazy(function()
	lazyCalls += 1
	return L.String():min(1)
end)
ok(lazyString, "x", "Lazy pass")
fails(lazyString, "", Codes.TooSmall, "Lazy fail")
suite:eq(lazyCalls, 1, "Lazy calls its function once")
ok(lazyString, "y", "Lazy second pass")
suite:eq(lazyCalls, 1, "Lazy keeps its inner schema")

suite:throws(function()
	L.Lazy(5)
end, "Lazy needs a function")
local lazyBad = L.Lazy(function()
	return L.String
end)
suite:check(not pcall(function()
	lazyBad:Validate("x")
end), "Lazy returning non-schema raises")
suite:check(not pcall(function()
	L.Lazy(function()
		error("lazy boom")
	end):Validate("x")
end), "Lazy function error raises")

local Category
Category = L.Object({
	Name = L.String():min(1),
	Children = L.Array(L.Lazy(function()
		return Category
	end))
		:max(16)
		:default(function()
			return {}
		end),
})
local tree = {
	Name = "root",
	Children = {
		{ Name = "child", Children = { { Name = "grandchild" } } },
	},
}
local treeResult = ok(Category, tree, "recursive Lazy category")
suite:eq(treeResult.Value.Children[1].Children[1].Name, "grandchild", "recursive Lazy deep value")
suite:eq(treeResult.Value.Children[1].Children[1].Children[1], nil, "recursive Lazy default empty children")
suite:eq(tree.Children[1].Children[1].Children, nil, "recursive Lazy does not mutate input")
local treeBad =
	fails(Category, { Name = "root", Children = { { Name = "" } } }, Codes.TooSmall, "recursive Lazy child issue")
suite:eq(treeBad.Issues[1].Path, "Children[1].Name", "recursive Lazy issue path")
fails(Category, { Name = "root", Children = { { Name = "a" }, 5 } }, Codes.InvalidType, "recursive Lazy bad child")

local lazyNullable = L.Lazy(function()
	return L.String()
end):nullable()
suite:eq(ok(lazyNullable, nil, "Lazy nullable").Value, nil, "Lazy nullable value")
local lazyDefault = L.Lazy(function()
	return L.String()
end):default("outer")
suite:eq(ok(lazyDefault, nil, "Lazy default").Value, "outer", "Lazy default value")
local lazyInnerDefault = L.Lazy(function()
	return L.String():default("inner")
end)
suite:eq(ok(lazyInnerDefault, nil, "Lazy inner default").Value, "inner", "Lazy inner default value")
local lazyField = L.Object({
	Next = L.Lazy(function()
		return L.Nil(L.String())
	end),
})
ok(lazyField, {}, "Object field with nullable Lazy missing")

-- Versioned object -----------------------------------------------------------

local PlayerData = L.Object({
	Coins = L.Integer():min(0),
	Gems = L.Integer():min(0),
	Inventory = L.Array(L.String()):max(50),
})
	:version(2)
	:upgrade(1, function(old)
		return {
			Coins = old.Coins or 0,
			Gems = old.Gold or 0,
			Inventory = old.Items or {},
		}
	end)

local oldInput = {
	Version = 1,
	Coins = 120,
	Gold = 30,
	Items = { "bread" },
}
local upgraded = ok(PlayerData, oldInput, "versioned upgrade")
suite:eq(upgraded.Value.Version, 2, "versioned output Version")
suite:eq(upgraded.Value.Gems, 30, "versioned upgrade reads old Gold")
suite:deepEq(upgraded.Value.Inventory, { "bread" }, "versioned upgrade reads old Items")
suite:eq(upgraded.Value.Coins, 120, "versioned upgrade keeps Coins")
suite:eq(oldInput.Version, 1, "versioned upgrade does not mutate input Version")
suite:eq(oldInput.Gold, 30, "versioned upgrade does not mutate input field")
suite:eq(oldInput.Gems, nil, "versioned upgrade does not add input field")

local noVersion = ok(PlayerData, { Coins = 5, Gold = 2 }, "no Version counts as 1")
suite:eq(noVersion.Value.Version, 2, "no Version upgraded output Version")
suite:eq(noVersion.Value.Gems, 2, "no Version upgraded field")
suite:deepEq(noVersion.Value.Inventory, {}, "no Version upgrade default inventory")

local currentInput = { Version = 2, Coins = 1, Gems = 2, Inventory = {} }
local currentResult = ok(PlayerData, currentInput, "current Version passes")
suite:check(currentResult.Value == currentInput, "current Version returns input unchanged")

local future =
	fails(PlayerData, { Version = 3, Coins = 1, Gems = 2, Inventory = {} }, Codes.VersionTooNew, "future Version")
suite:eq(future.Issues[1].Path, "Version", "VersionTooNew path")
suite:eq(future.Issues[1].Message, "Version must be at most 2.", "VersionTooNew message")

for _, badVersion in ipairs({ "2", 0, -1, 1.5, 0 / 0, math.huge }) do
	local badVersionResult = fails(
		PlayerData,
		{ Version = badVersion, Coins = 1, Gems = 2, Inventory = {} },
		Codes.InvalidVersion,
		"bad Version " .. tostring(badVersion)
	)
	suite:eq(badVersionResult.Issues[1].Path, "Version", "InvalidVersion path " .. tostring(badVersion))
end
fails(PlayerData, { Version = nil, Coins = -1, Gold = 0 }, Codes.TooSmall, "upgrade result still checked")

local steps = {}
local Chained = L.Object({ Value = L.Integer() })
	:version(3)
	:upgrade(1, function(old)
		table.insert(steps, 1)
		return { Value = (old.Value or 0) + 1, Step = 1 }
	end)
	:upgrade(2, function(old)
		table.insert(steps, 2)
		return { Value = old.Value * 10 }
	end)
local chainedResult = ok(Chained, { Version = 1, Value = 2 }, "chained upgrades")
suite:eq(chainedResult.Value.Value, 30, "chained upgrade value")
suite:eq(chainedResult.Value.Version, 3, "chained upgrade Version")
suite:eq(chainedResult.Value.Step, nil, "chained upgrade output stripped unknown")
suite:eq(table.concat(steps, ","), "1,2", "upgrades run in order")

local bare = L.Object({ A = L.String() }):version(1)
local bareInput = { A = "x" }
local bareResult = ok(bare, bareInput, "version 1 adds Version")
suite:eq(bareResult.Value.Version, 1, "version 1 output Version")
suite:eq(bareInput.Version, nil, "version 1 does not mutate input")

local bareExplicit = { A = "x", Version = 1 }
local bareExplicitResult = ok(bare, bareExplicit, "version 1 explicit unchanged")
suite:check(bareExplicitResult.Value == bareExplicit, "version 1 explicit returns input")

local StrictVersioned = L.Object({ A = L.String() }):strict():version(2):upgrade(1, function(old)
	return { A = old.A, Extra = true }
end)
fails(StrictVersioned, { Version = 1, A = "x" }, Codes.UnknownKey, "upgraded output goes through strict checks")

local mutatingUpgrade = L.Object({ Value = L.Integer() }):version(2):upgrade(1, function(old)
	old.Value = 99
	return old
end)
local mutateInput = { Version = 1, Value = 1 }
local mutateResult = ok(mutatingUpgrade, mutateInput, "upgrade mutating its argument")
suite:eq(mutateInput.Value, 1, "upgrade argument is a copy of input")
suite:eq(mutateResult.Value.Value, 99, "upgrade mutation reaches output")

local raisingUpgrade = L.Object({ A = L.String() }):version(2):upgrade(1, function()
	error("upgrade boom")
end)
local raisingResult =
	fails(raisingUpgrade, { Version = 1, A = "x" }, Codes.UpgradeFailed, "upgrade raising is an issue")
suite:check(raisingResult.Issues[1].Message ~= nil, "upgrade failure has a message")
suite:check(
	pcall(function()
		raisingUpgrade:Validate({ Version = 1, A = "x" })
	end),
	"raising upgrade does not throw"
)

local nonTableUpgrade = L.Object({ A = L.String() }):version(2):upgrade(1, function()
	return "not a table"
end)
fails(nonTableUpgrade, { Version = 1, A = "x" }, Codes.UpgradeFailed, "upgrade returning non-table is an issue")

suite:throws(function()
	local MissingStep = L.Object({ A = L.String() }):version(3):upgrade(1, function(old)
		return old
	end)
	MissingStep:Validate({ A = "x" })
end, "missing upgrade step raises schema error")
suite:throws(function()
	local NoUpgrade = L.Object({ A = L.String() }):version(2)
	NoUpgrade:Validate({ A = "x" })
end, "missing all upgrade steps raises schema error")
suite:throws(function()
	local FutureUpgrade = L.Object({ A = L.String() }):version(1):upgrade(1, function(old)
		return old
	end)
	FutureUpgrade:Validate({ A = "x" })
end, "upgrade from current version raises schema error")
suite:throws(function()
	L.Object({ A = L.String() })
		:version(2)
		:upgrade(1, function(old)
			return old
		end)
		:upgrade(2, function(old)
			return old
		end)
end, "upgrade from future version raises schema error")
suite:throws(function()
	L.Object({ A = L.String() })
		:upgrade(1, function(old)
			return old
		end)
		:upgrade(1, function(old)
			return old
		end)
		:version(2)
end, "duplicate upgrade raises")
suite:throws(function()
	L.Object({ A = L.String() }):version(0)
end, "version 0 raises")
suite:throws(function()
	L.Object({ A = L.String() }):version(1.5)
end, "fraction version raises")
suite:throws(function()
	L.Object({ A = L.String() }):version("2")
end, "string version raises")
suite:throws(function()
	L.Object({ A = L.String() }):upgrade(0, function()
		return {}
	end)
end, "upgrade from 0 raises")
suite:throws(function()
	L.Object({ A = L.String() }):upgrade(1, 5)
end, "upgrade fn must be function")
suite:throws(function()
	L.String():version(2)
end, "version only Object")
suite:throws(function()
	L.String():upgrade(1, function()
		return {}
	end)
end, "upgrade only Object")
suite:throws(function()
	L.Object({ Version = L.Number() }):version(2)
end, "Version field with versioned Object raises")
suite:throws(function()
	L.Object({ Version = L.Number() }):upgrade(1, function(old)
		return old
	end)
end, "Version field with upgrade raises at once")
suite:throws(function()
	L.Object({ A = L.String() })
		:upgrade(1, function(old)
			return old
		end)
		:version(1)
end, "version rejects an upgrade step at or above it")
suite:throws(function()
	L.Object({ A = L.String() })
		:version(2)
		:upgrade(1, function(old)
			return old
		end)
		:extend({ Version = L.Number() })
end, "extend cannot add Version to versioned Object")
suite:throws(function()
	L.Object({ A = L.String() })
		:version(2)
		:upgrade(1, function(old)
			return old
		end)
		:merge(L.Object({ Version = L.Number() }))
end, "merge cannot add Version to versioned Object")
ok(L.Object({ Version = L.Number() }), { Version = 5 }, "non-versioned Version is a normal field")

assert(suite:report())
