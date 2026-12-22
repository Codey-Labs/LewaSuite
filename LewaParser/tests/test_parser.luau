local Harness = require("./harness")
local Parser = Harness.loadFile("Parser")
local E = Harness.loadFile("Enums")

local suite = Harness.suite("parser")

local function parse(src)
	return Parser.parse(src)
end

local function kindsOfStmts(result)
	local out = {}
	for _, node in ipairs(result.root.statements) do
		out[#out + 1] = tostring(node.kind)
	end
	return out
end

do
	local r = parse("local x = 1\nlocal y = x + 2\nreturn y")
	suite:eq(#r.errors, 0, "basic parse no errors")
	suite:eq(#r.root.statements, 3, "basic statement count")
	suite:eq(r.root.statements[1].kind, E.Statements.Local, "local kind")
	suite:eq(r.root.statements[1].names[1], "x", "local name")
	suite:eq(r.root.statements[2].values[1].kind, E.Expressions.Binary, "binary value")
	suite:eq(r.root.statements[2].values[1].op, E.BinaryOps.Add, "binary op")
	suite:eq(r.root.statements[3].values[1].kind, E.Expressions.Local, "local reference")
	suite:eq(r.root.statements[3].values[1].variable, r.root.statements[2].variables[1], "resolved local variable")
	suite:eq(r.root.statements[1].variables[1].reads, 1, "x read count")
	suite:eq(r.root.statements[2].variables[1].reads, 1, "y read count")
end

do
	local src = [[
local function add(a: number, b: number): number
	local sum = a + b
	return sum
end

local t = { 1, 2, key = "value", [true] = 3 }
for i = 1, 10, 2 do
	if i % 2 == 0 then
		print(i)
	elseif i > 5 then
		continue
	else
		break
	end
end
while t.key do
	t = nil
end
repeat
	local done = true
until done
]]
	local r = parse(src)
	suite:eq(#r.errors, 0, "complex parse no errors")
	local names = { "LocalFunction", "Local", "For", "While", "Repeat" }
	for i, name in ipairs(names) do
		local node = r.root.statements[i]
		suite:eq(node.kind, E.Statements[name], "statement " .. i .. " kind " .. name)
	end
	local fnStmt = r.root.statements[1]
	suite:eq(fnStmt.name, "add", "function name")
	suite:eq(fnStmt.func.displayName, "add", "function display name")
	suite:eq(#fnStmt.func.parameters, 2, "param count")
	suite:eq(fnStmt.func.returnType.kind, E.Types.Name, "return type kind")
	suite:eq(fnStmt.func.returnType.name, "number", "return type name")
	local tbl = r.root.statements[2].values[1]
	suite:eq(tbl.kind, E.Expressions.Table, "table kind")
	suite:eq(#tbl.items, 4, "table items")
	suite:eq(tbl.items[1].kind, E.TableItems.Value, "array item")
	suite:eq(tbl.items[3].kind, E.TableItems.NameKey, "name key")
	suite:eq(tbl.items[4].kind, E.TableItems.Key, "computed key")
	local forNode = r.root.statements[3]
	suite:eq(forNode.variable.name, "i", "loop var name")
	suite:eq(forNode.start.value, 1, "loop start")
	suite:eq(forNode.limit.value, 10, "loop limit")
	suite:eq(forNode.step.value, 2, "loop step")
	local ifNode = forNode.body.statements[1]
	suite:eq(ifNode.kind, E.Statements.If, "if kind")
	suite:eq(#ifNode.elseIfs, 1, "elseif count")
	suite:eq(ifNode.elseIfs[1].block.statements[1].kind, E.Statements.Continue, "continue kind")
	suite:eq(ifNode.elseBlock.statements[1].kind, E.Statements.Break, "break kind")
end

do
	local src = [[
local a, b = 1, "two"
a, b = b, a
a += 2
a ..= "x"
local s = `hello {a} and {b}!`
local f = function(x) return x * 2 end
local g = if a > 1 then "big" else "small"
local c = (a + b) :: any
local h = obj:method(1, 2) .field[3]
]]
	local r = parse(src)
	suite:eq(#r.errors, 0, "expressions parse no errors")
	suite:eq(r.root.statements[1].kind, E.Statements.Local, "local multi")
	suite:eq(#r.root.statements[1].names, 2, "multi names")
	suite:eq(r.root.statements[2].kind, E.Statements.Assign, "assign")
	suite:eq(#r.root.statements[2].targets, 2, "assign targets")
	suite:eq(r.root.statements[3].kind, E.Statements.CompoundAssign, "compound")
	suite:eq(r.root.statements[3].op, E.BinaryOps.Add, "compound op")
	suite:eq(r.root.statements[4].op, E.BinaryOps.Concat, "concat compound op")
	local interp = r.root.statements[5].values[1]
	suite:eq(interp.kind, E.Expressions.InterpolatedString, "interp expr")
	suite:eq(#interp.segments, 5, "interp segments")
	suite:eq(interp.segments[1].kind, E.StringParts.Text, "interp text segment")
	suite:eq(interp.segments[2].kind, E.StringParts.Expression, "interp expr segment")
	suite:eq(r.root.statements[6].values[1].kind, E.Expressions.Function, "func expr")
	suite:eq(r.root.statements[7].values[1].kind, E.Expressions.IfElse, "ifelse expr")
	suite:eq(r.root.statements[8].values[1].kind, E.Expressions.TypeCast, "typecast expr")
	local call = r.root.statements[9].values[1]
	suite:eq(call.kind, E.Expressions.Index, "index suffix")
	suite:eq(call.object.kind, E.Expressions.Field, "field suffix")
	suite:eq(call.object.object.kind, E.Expressions.Call, "call suffix")
	suite:eq(call.object.object.method, "method", "method name")
end

do
	local src = [[
export type Map<K, V> = { [K]: V }
type Fn<T> = (a: T, b: number) -> (T, string)
type U = { x: number, y: string? } & { [string]: any }
type G = typeof(math.max) | "literal" | true
type function make(a) return a end
]]
	local r = parse(src)
	suite:eq(#r.errors, 0, "types parse no errors")
	suite:eq(#r.root.statements, 5, "type statement count")
	local mapAlias = r.root.statements[1]
	suite:eq(mapAlias.kind, E.Statements.TypeAlias, "alias kind")
	suite:eq(mapAlias.exported, true, "exported alias")
	suite:eq(mapAlias.name, "Map", "alias name")
	suite:eq(#mapAlias.generics, 2, "alias generics")
	suite:eq(mapAlias.type_.kind, E.Types.Table, "table type")
	suite:eq(mapAlias.type_.fields[1].kind, E.TypeFields.Key, "table type key field")
	suite:eq(r.root.statements[2].type_.kind, E.Types.Function, "function type")
	suite:eq(r.root.statements[2].type_.returns.kind, E.Types.Tuple, "returns tuple")
	suite:eq(#r.root.statements[2].type_.returns.items, 2, "returns tuple size")
	suite:eq(r.root.statements[3].type_.kind, E.Types.Intersection, "intersection")
	suite:eq(r.root.statements[4].type_.kind, E.Types.Union, "union")
	suite:eq(r.root.statements[5].kind, E.Statements.TypeFunction, "type function")
end

do
	local r = parse("local a = = 2\nlocal b = 3")
	suite:check(#r.errors >= 1, "recovery records error")
	suite:eq(#r.root.statements, 2, "recovery keeps statements")
	suite:eq(r.root.statements[1].kind, E.Statements.Error, "recovery error node")
	suite:eq(r.root.statements[2].kind, E.Statements.Local, "recovery resumes local")
	suite:eq(r.root.statements[2].names[1], "b", "recovery resumed name")
end

do
	local r = parse("if x then\nlocal y = 1\n")
	suite:check(#r.errors >= 1, "missing end is an error")
end

do
	local r = parse("local x = 1 -- comment\n--!strict\n")
	suite:eq(#r.errors, 0, "comments parse no errors")
	suite:eq(#r.comments, 2, "comment count")
end

-- Typed variable records -------------------------------------------------------
do
	local src = [[
local function greet(person: string, times: number): string
	for i: number = 1, times do
		print(person, i)
	end
	for key: string, value: { n: number }? in pairs({}) do
		print(key, value)
	end
	return string.rep(person, times)
end
return greet
]]
	local r = parse(src)
	suite:eq(#r.errors, 0, "typed variables parse no errors")
	local vars = {}
	for _, variable in ipairs(r.variables) do
		vars[variable.name] = variable
	end
	suite:eq(vars.person.type_.kind, E.Types.Name, "person variable type kind")
	suite:eq(vars.person.type_.name, "string", "person variable type name")
	suite:eq(vars.times.type_.kind, E.Types.Name, "times variable type kind")
	suite:eq(vars.times.type_.name, "number", "times variable type name")
	suite:eq(vars.i.type_.kind, E.Types.Name, "numeric loop variable type kind")
	suite:eq(vars.i.type_.name, "number", "numeric loop variable type name")
	suite:eq(vars.key.type_.kind, E.Types.Name, "generic loop key type kind")
	suite:eq(vars.key.type_.name, "string", "generic loop key type name")
	suite:eq(vars.value.type_.kind, E.Types.Optional, "generic loop value type kind")
	suite:eq(vars.value.type_.type_.kind, E.Types.Table, "generic loop value table type")
	local fn = r.root.statements[1].func
	suite:eq(vars.person.type_, fn.parameters[1].type_, "person variable shares parameter type node")
	suite:eq(vars.times.type_, fn.parameters[2].type_, "times variable shares parameter type node")
	local forNode = fn.body.statements[1]
	suite:eq(forNode.variable.type_, vars.i.type_, "numeric loop variable keeps type")
	local forInNode = fn.body.statements[2]
	suite:eq(forInNode.variables[1].type_, vars.key.type_, "generic loop key keeps type")
	suite:eq(forInNode.variables[2].type_, vars.value.type_, "generic loop value keeps type")
end

-- Mixed typed/untyped loops and parameter record coverage ----------------------
do
	local r = parse([[
for a, b: number in pairs({}) do print(a, b) end
for c: string, d in pairs({}) do print(c, d) end
]])
	suite:eq(#r.errors, 0, "mixed typed loops parse no errors")
	local vars = {}
	for _, variable in ipairs(r.variables) do
		vars[variable.name] = variable
	end
	suite:eq(vars.a.type_, nil, "untyped first generic loop variable has no type")
	suite:eq(vars.b.type_.name, "number", "typed second generic loop variable type")
	suite:eq(vars.c.type_.name, "string", "typed first generic loop variable type")
	suite:eq(vars.d.type_, nil, "untyped second generic loop variable has no type")
end

do
	local r = parse([[
local f = function(item: string?) end
function obj.run(count: number) end
function obj:method(name: string) end
]])
	suite:eq(#r.errors, 0, "typed function forms parse no errors")
	local vars = {}
	for _, variable in ipairs(r.variables) do
		vars[variable.name] = variable
	end
	suite:eq(vars.item.type_.kind, E.Types.Optional, "function expression parameter optional type")
	suite:eq(vars.item.type_.type_.name, "string", "function expression parameter inner type")
	suite:eq(vars.count.type_.name, "number", "function statement parameter type")
	suite:eq(vars.name.type_.name, "string", "method parameter type")
	suite:eq(vars.self.type_, nil, "implicit self has no type")
end

do
	local r = parse("for i: number = = 1 do end\nlocal after = 1")
	suite:eq(#r.errors, 1, "malformed typed for records one error")
	suite:eq(#r.root.statements, 2, "malformed typed for keeps following statement")
	suite:eq(r.root.statements[2].kind, E.Statements.Local, "recovered statement kind")
	suite:eq(r.root.statements[2].names[1], "after", "recovered statement name")
end

-- Const declarations --------------------------------------------------------
do
	local r = parse([[ 
const x: number = 1
const y = x + 1
const a, b: string = 1, "two"
const function double(value: number): number
	return value * 2
end
@native
const function fast(value: number): number
	return value
end
]])
	suite:eq(#r.errors, 0, "const declarations parse no errors")
	local x = r.root.statements[1]
	suite:eq(x.kind, E.Statements.Local, "const binding uses Local statement kind")
	suite:eq(x.isConst, true, "const binding isConst flag")
	suite:eq(x.keyword, "const", "const keyword field")
	suite:eq(x.names[1], "x", "const binding name")
	suite:eq(x.variables[1].kind, E.VariableKinds.Const, "const variable kind")
	suite:eq(x.variables[1].constant, true, "const variable flag")
	suite:eq(x.variables[1].type_.name, "number", "typed const annotation")
	local y = r.root.statements[2]
	suite:eq(y.isConst, true, "untyped const flag")
	suite:eq(y.variables[1].type_, nil, "untyped const has no annotation")
	local multi = r.root.statements[3]
	suite:eq(#multi.variables, 2, "multiple const bindings")
	suite:eq(multi.variables[2].type_.name, "string", "second const binding type")
	local fn = r.root.statements[4]
	suite:eq(fn.kind, E.Statements.LocalFunction, "const function kind")
	suite:eq(fn.isConst, true, "const function flag")
	suite:eq(fn.keyword, "const", "const function keyword")
	suite:eq(fn.variable.kind, E.VariableKinds.Const, "const function variable kind")
	suite:eq(fn.variable.constant, true, "const function constant flag")
	suite:eq(fn.func.returnType.name, "number", "const function return type")
	local nativeFn = r.root.statements[5]
	suite:eq(nativeFn.kind, E.Statements.LocalFunction, "attributed const function kind")
	suite:eq(nativeFn.isConst, true, "attributed const function flag")
	suite:eq(#nativeFn.attributes, 1, "attributed const function attribute")

	local contextual = parse("local const = 1\nconst = 2\nconst()\nconst.field = 3\nif const then print(const) end")
	suite:eq(#contextual.errors, 0, "const stays contextual")
	suite:eq(contextual.root.statements[1].isConst, false, "local const is a normal local")
	suite:eq(contextual.root.statements[2].kind, E.Statements.Assign, "const = 2 is assignment")
	suite:eq(contextual.root.statements[3].kind, E.Statements.ExprStatement, "const() is call")
	suite:eq(contextual.root.statements[4].kind, E.Statements.Assign, "const.field is field assignment")

	local bad = parse("const missing\nlocal after = 1")
	suite:check(#bad.errors >= 1, "const requires initializer")
	suite:eq(#bad.root.statements, 2, "const error recovers")
	suite:eq(bad.root.statements[2].kind, E.Statements.Local, "statement after bad const parses")
	suite:eq(bad.root.statements[2].names[1], "after", "recovered local name")
end

-- Scope tests
do
	local src = [[
local x = 1
do
	local x = 2
	print(x)
end
print(x)
]]
	local r = parse(src)
	suite:eq(#r.errors, 0, "scope parse no errors")
	local outer = r.root.statements[1].variables[1]
	local inner = r.root.statements[2].body.statements[1].variables[1]
	suite:eq(outer.reads, 1, "outer read count")
	suite:eq(inner.reads, 1, "inner read count")
	suite:eq(inner.shadows, outer, "inner shadows outer")
end

-- Export values --------------------------------------------------------------
do
	local src = [[
export local count = 0
export local settings: Settings = getSettings()
export local a, b, c = 1, 2, 3
export local d
export const MAX_ITEMS = 10
export function double(value: number): number
	return value * 2
end
@native
export function init()
end
]]
	local r = parse(src)
	suite:eq(#r.errors, 0, "export values parse no errors")
	suite:eq(#r.root.statements, 7, "export values statement count")
	for i = 1, 5 do
		local node = r.root.statements[i]
		suite:eq(node.kind, E.Statements.Local, "export local/const kind " .. i)
		suite:eq(node.exported, true, "export local/const flag " .. i)
		suite:eq(node.keyword, "export", "export local/const keyword " .. i)
		for _, variable in ipairs(node.variables) do
			suite:eq(variable.exported, true, "export local/const variable exported " .. i)
		end
	end
	local count = r.root.statements[1]
	suite:eq(count.isConst, false, "export local is not const")
	suite:eq(count.variables[1].kind, E.VariableKinds.Local, "export local variable kind")
	suite:eq(count.variables[1].constant, nil, "export local can be reassigned")
	suite:eq(count.variables[1].reads, 0, "export local read count")
	local maxItems = r.root.statements[5]
	suite:eq(maxItems.isConst, true, "export const isConst")
	suite:eq(maxItems.variables[1].kind, E.VariableKinds.Const, "export const variable kind")
	suite:eq(maxItems.variables[1].constant, true, "export const constant flag")
	local double = r.root.statements[6]
	suite:eq(double.kind, E.Statements.LocalFunction, "export function kind")
	suite:eq(double.exported, true, "export function flag")
	suite:eq(double.isConst, true, "export function isConst")
	suite:eq(double.keyword, "export", "export function keyword")
	suite:eq(double.variable.exported, true, "export function variable exported")
	suite:eq(double.variable.kind, E.VariableKinds.Const, "export function variable kind")
	suite:eq(double.variable.constant, true, "export function constant flag")
	suite:eq(double.func.returnType.name, "number", "export function return type")
	local init = r.root.statements[7]
	suite:eq(init.exported, true, "attributed export function flag")
	suite:eq(#init.attributes, 1, "attributed export function attribute")

	local contextual = parse("local export = 1\nexport = 2\nexport.field = 3\nexport()")
	suite:eq(#contextual.errors, 0, "export stays contextual")
	suite:eq(contextual.root.statements[1].kind, E.Statements.Local, "local export is a normal local")
	suite:eq(contextual.root.statements[1].names[1], "export", "local export name")
	suite:eq(contextual.root.statements[2].kind, E.Statements.Assign, "export = 2 is assignment")
	suite:eq(contextual.root.statements[3].kind, E.Statements.Assign, "export.field is field assignment")
	suite:eq(contextual.root.statements[4].kind, E.Statements.ExprStatement, "export() is a call")

	local shadow = parse("local function foo() return 1 end\nexport function foo() return 2 end")
	suite:eq(#shadow.errors, 0, "exported shadowing allowed")
	suite:eq(shadow.root.statements[2].variable.shadows, shadow.root.statements[1].variable, "export shadows local")

	local duplicate = parse("export local foo = 1\nexport local foo = 2\nlocal after = 3")
	suite:check(#duplicate.errors >= 1, "duplicate export is an error")
	suite:check(string.find(duplicate.errors[1].message, "Duplicate exported identifier", 1, true) ~= nil, "duplicate export message")
	suite:eq(#duplicate.root.statements, 3, "duplicate export recovers")

	local nested = parse("if flag then\n\texport local bar = 1\nend")
	suite:check(#nested.errors >= 1, "nested export is an error")
	suite:check(string.find(nested.errors[1].message, "top-level", 1, true) ~= nil, "nested export message")

	local conflict = parse("export local a = 1\nreturn { b = 2 }")
	suite:check(#conflict.errors >= 1, "export with return is an error")
	suite:check(string.find(conflict.errors[1].message, "export/return conflict", 1, true) ~= nil, "export return conflict message")
	suite:eq(#conflict.root.statements, 2, "export return conflict still parses")

	local earlyReturn = parse("if skip then return end\nexport local a = 1")
	suite:check(#earlyReturn.errors >= 1, "top-level branch return conflicts with export")
	local typeOnly = parse("export type Point = { x: number }\nreturn { x = 1 }")
	suite:eq(#typeOnly.errors, 0, "export type with return still allowed")
	suite:eq(#typeOnly.root.statements, 2, "export type with return statement count")

	local badLocalFn = parse("export local function f() end\nlocal after = 1")
	suite:check(#badLocalFn.errors >= 1, "export local function is an error")
	suite:eq(#badLocalFn.root.statements, 2, "export local function recovers")
	local badConstFn = parse("export const function f() end\nlocal after = 1")
	suite:check(#badConstFn.errors >= 1, "export const function is an error")
	suite:eq(#badConstFn.root.statements, 2, "export const function recovers")
	local badConst = parse("export const missing\nlocal after = 1")
	suite:check(#badConst.errors >= 1, "export const requires initializer")
	suite:eq(#badConst.root.statements, 2, "export const error recovers")
	local badAttribute = parse("@native export local x = 1")
	suite:check(#badAttribute.errors >= 1, "attribute with export local is an error")
	local typeFn = parse("export local x = 1\ntype function helper()\n\treturn number\nend")
	suite:eq(#typeFn.errors, 0, "type function return does not conflict with export")
end

assert(suite:report())
