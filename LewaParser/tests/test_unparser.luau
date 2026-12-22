local Harness = require("./harness")
local LewaParser = Harness.LoadMain()
local E = LewaParser.Enums

local suite = Harness.suite("unparser")

-- Round-trips source: parse, unparse, parse again, unparse again.
local function roundTrip(src, label)
	local doc = LewaParser.Parse(src)
	if not doc.ok then
		suite:fail((label or "roundtrip") .. ": parse errors: " .. (doc.errors[1] and doc.errors[1].message or "?"))
		return nil
	end
	local out1 = doc:Unparse()
	local doc2 = LewaParser.Parse(out1)
	if not doc2.ok then
		suite:fail((label or "roundtrip") .. ": unparsed code has errors: " .. (doc2.errors[1] and doc2.errors[1].message or "?") .. "\n" .. out1)
		return nil
	end
	local out2 = doc2:Unparse()
	if out1 ~= out2 then
		suite:fail((label or "roundtrip") .. ": unparse not stable\n--- 1\n" .. out1 .. "\n--- 2\n" .. out2)
		return nil
	end
	suite.passed += 1
	return out1
end

-- Literals and expressions
roundTrip("return 1, 0x10, 0b101, 1_000, 1.5e2, .5, 2^3", "numbers")
roundTrip([==[return "a", 'b', [[long]], [=[long2]=], true, false, nil, ...]==], "literals")
roundTrip("return `hi {name} and {1 + 2}! {`nested {x}`}`", "interp")
roundTrip("return { 1, 2; key = 3, [expr] = 4, }", "table")
roundTrip("return f(1, 2)(3).field[index]:method{4}:other'5'", "suffixes")
roundTrip("return -x ^ 2, 2 ^ -3, - -x, not not x, #t", "unary power")
roundTrip("return a .. b .. c, a - (b - c), (a + b) * c, a / b // c % d", "binary")
roundTrip("return a == b, a ~= b, a < b, a <= b, a > b, a >= b, a and b or c", "compare logic")
roundTrip("return if a then b elseif c then d else e", "if expression")
roundTrip("return x :: number, (x :: any).field", "type cast")
roundTrip("return function(a: number, ...: string): number return a end", "function expression")
roundTrip("return a.b.c, a[b][c], a:b(), a:WaitForChild('X')", "index calls")
roundTrip("return math.max(1, 2)", "call args")
roundTrip("f[[str]]", "string call sugar")
roundTrip("f{1, 2}", "table call sugar")

-- Statements
roundTrip([[
local a, b = 1, 2
local typed: number, other: string = 3, "x"
a, b = b, a
a += 1
a -= 2
a *= 3
a /= 4
a //= 5
a %= 6
a ^= 7
a ..= "s"
]], "assignments")

roundTrip([[
local function fact(n: number): number
	if n <= 1 then
		return 1
	elseif n == 2 then
		return 2
	else
		return n * fact(n - 1)
	end
end
]], "if statement")

roundTrip([[
for i: number = 1, 10 do
	print(i)
end
for key: string, value: { n: number }? in pairs(t) do
	print(key, value)
end
for loose, typed: number? in pairs(t) do
	print(loose, typed)
end
for i = 1, 10 do
	print(i)
end
for i = 10, 1, -1 do
	print(i)
end
for k, v in pairs(t), nil do
	print(k, v)
end
while true do
	break
end
repeat
	local x = 1
until x > 0
do
	local y = 2
end
]], "loops")

roundTrip([[
function foo() end
function a.b.c(x) return x end
function a.b:method(x) return self, x end
function object:other() end
@native
local function fast(x) return x end
@native
function globalFn() end
]], "functions")

roundTrip([[
type A = number
export type Map<K, V> = { [K]: V }
type Fn<T, U...> = (a: T, b: number, ...string) -> (T, U...)
type Obj = { x: number, y: string?, [string]: any }
type Combined = (A & B) | C | nil
type Lit = "a" | "b" | true | false
type UseTypeof = typeof(math.max)
type Generic = Array<number> | Map<string, { number }>
type function tf(a, b, ...)
	return a
end
]], "types")

roundTrip(";;; local a = 1 ; return a ;", "semicolons")

roundTrip([[
const x: number = 1
const a, b: string = "x", "y"
const function double(value: number): number
	return value * 2
end
@native
const function fast(value: number): number
	return value
end
]], "const declarations")

-- Check specific unparse outputs
do
	local doc = LewaParser.Parse("local x:number=1\nreturn x+2")
	local out = doc:Unparse()
	suite:eq(out, "local x: number = 1\nreturn x + 2", "canonical formatting")
	local doc2 = LewaParser.Parse("local x = -y ^ 2")
	suite:eq(doc2:Unparse(), "local x = -y ^ 2", "unary power formatting")
	local doc3 = LewaParser.Parse("local x = (a + b) * c")
	suite:eq(doc3:Unparse(), "local x = (a + b) * c", "paren kept")
	local doc4 = LewaParser.Parse("local x = a :: number")
	suite:eq(doc4:Unparse(), "local x = a :: number", "cast formatting")
	local constDoc = LewaParser.Parse("const x:number=1\nconst function f(a:number):number return a end")
	suite:eq(
		constDoc:Unparse(),
		"const x: number = 1\nconst function f(a: number): number\n    return a\nend",
		"const canonical formatting"
	)
end

-- Typed local AST
do
	local doc = LewaParser.Parse("local x: number = 1")
	suite:check(doc.ok, "typed local ok")
	local stmt = doc.root.statements[1]
	suite:eq(stmt.kind, E.Statements.Local, "typed local kind")
	suite:eq(stmt.variables[1].type_.kind, E.Types.Name, "typed local type node")
	suite:eq(stmt.variables[1].type_.name, "number", "typed local type name")
	suite:eq(doc:Unparse(stmt.variables[1].type_), "number", "unparse standalone type node")
end

-- Typed loops unparse with annotations
do
	local doc = LewaParser.Parse("for i:number=1,10 do print(i) end\nfor k:string, v:number? in pairs(t) do print(k, v) end")
	suite:check(doc.ok, "typed loops parse")
	suite:eq(
		doc:Unparse(),
		"for i: number = 1, 10 do\n    print(i)\nend\nfor k: string, v: number? in pairs(t) do\n    print(k, v)\nend",
		"typed loops unparse canonical"
	)
	local cfgDoc = LewaParser.Parse("local cfg: { retries: number }? = nil")
	local cfgVar = cfgDoc.root.statements[1].variables[1]
	suite:eq(cfgDoc:Unparse(cfgVar.type_), "{retries: number}?", "unparse complex standalone type node")
end

-- Unparse a single node
do
	local doc = LewaParser.Parse("local x = 1 + 2")
	suite:eq(LewaParser.Unparse(doc.root.statements[1].values[1]), "1 + 2", "unparse expression node")
	suite:eq(doc:Unparse(doc.root.statements[1]), "local x = 1 + 2", "doc unparse node")
end

-- Export values unparse canonically
do
	local src = [[
export local count = 0
export local a,b = 1,2
export const MAX_ITEMS:number = 10
export function double(value:number):number
return value*2
end
@native
export function init()
end
]]
	local doc = LewaParser.Parse(src)
	suite:check(doc.ok, "export values parse for unparse")
	local out = doc:Unparse()
	suite:eq(
		out,
		"export local count = 0\nexport local a, b = 1, 2\nexport const MAX_ITEMS: number = 10\nexport function double(value: number): number\n    return value * 2\nend\n@native\nexport function init() end",
		"export values canonical formatting"
	)
	local reparsed = LewaParser.Parse(out)
	suite:check(reparsed.ok, "export values unparse roundtrip parses")
	suite:eq(reparsed:Unparse(), out, "export values unparse roundtrip stable")
	local contextual = LewaParser.Parse("local export = 1\nexport = 2")
	suite:eq(contextual:Unparse(), "local export = 1\nexport = 2", "contextual export unparse")
end

assert(suite:report())
