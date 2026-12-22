local Harness = require("./harness")
local LewaParser = Harness.LoadMain()
local E = LewaParser.Enums
local Walk = Harness.loadFile("Doc/Walk")

local suite = Harness.suite("conditional-fuzz")

-- Deterministic random generator (Park-Miller LCG) --------------------------
local state = 135792468
local function random(n: number): number
	state = (state * 16807) % 2147483647
	return (state % n) + 1
end
local function chance(percent: number): boolean
	return random(100) <= percent
end
local function pick(list)
	return list[random(#list)]
end

local nameCounter = 0
local function freshName(i: number, tag: string): string
	nameCounter += 1
	return tag .. "_" .. i .. "_" .. nameCounter
end

local function withVar(vars, name)
	local copy = table.clone(vars)
	table.insert(copy, 1, name)
	return copy
end

local genExpr, genInit

genInit = function(depth: number, vars, i: number): string
	local choice = random(5)
	if choice == 1 then
		return "get(" .. i .. ", " .. genExpr(depth, vars, i) .. ")"
	elseif choice == 2 then
		return "{ seed = " .. i .. ", v = " .. genExpr(depth, vars, i) .. " }"
	elseif choice == 3 then
		return "(" .. genExpr(depth, vars, i) .. ")"
	elseif choice == 4 then
		return "lookup[" .. i .. "]"
	else
		return "table_" .. random(9) .. "[" .. random(9) .. "]"
	end
end

genExpr = function(depth: number, vars, i: number): string
	if depth <= 0 then
		local choice = random(8)
		if choice == 1 then
			return tostring(random(1000))
		elseif choice == 2 then
			return '"s' .. random(100) .. '"'
		elseif choice == 3 then
			return pick({ "true", "false", "nil" })
		elseif choice == 4 then
			if #vars > 0 then
				return pick(vars)
			end
			return "g_" .. random(50)
		elseif choice == 5 then
			return "box_" .. random(20)
		elseif choice == 6 then
			return "(" .. random(99) .. " + " .. random(99) .. ")"
		elseif choice == 7 then
			return "fn_" .. random(20) .. "(" .. random(9) .. ")"
		else
			return "`t" .. random(20) .. "`"
		end
	end
	local choice = random(14)
	if choice == 1 then
		return "(" .. genExpr(depth - 1, vars, i) .. " + " .. genExpr(depth - 1, vars, i) .. ")"
	elseif choice == 2 then
		return "(" .. genExpr(depth - 1, vars, i) .. " or " .. genExpr(depth - 1, vars, i) .. ")"
	elseif choice == 3 then
		return "(not " .. genExpr(depth - 1, vars, i) .. ")"
	elseif choice == 4 then
		return "(#" .. genExpr(depth - 1, vars, i) .. ")"
	elseif choice == 5 then
		return "(-" .. genExpr(depth - 1, vars, i) .. ")"
	elseif choice == 6 then
		return "{ seed = " .. i .. ", value = " .. genExpr(depth - 1, vars, i) .. " }"
	elseif choice == 7 then
		local p = freshName(i, "p")
		return "function(" .. p .. ") return " .. genExpr(depth - 1, withVar(vars, p), i) .. " end"
	elseif choice == 8 then
		local b = freshName(i, "eb")
		return "(if local "
			.. b
			.. " = "
			.. genInit(depth - 1, vars, i)
			.. " then "
			.. genExpr(depth - 1, withVar(vars, b), i)
			.. " else "
			.. genExpr(depth - 1, vars, i)
			.. ")"
	elseif choice == 9 then
		local b = freshName(i, "cb")
		return "(if const "
			.. b
			.. " = "
			.. genInit(depth - 1, vars, i)
			.. " then "
			.. genExpr(depth - 1, withVar(vars, b), i)
			.. " else "
			.. genExpr(depth - 1, vars, i)
			.. ")"
	elseif choice == 10 then
		return "(" .. genExpr(depth - 1, vars, i) .. " :: any)"
	elseif choice == 11 then
		return "`v{" .. genExpr(depth - 1, vars, i) .. "}`"
	elseif choice == 12 then
		return "obj_" .. random(9) .. ":method(" .. genExpr(depth - 1, vars, i) .. ")"
	elseif choice == 13 then
		return "(" .. genExpr(depth - 1, vars, i) .. ")"
	else
		return "f_" .. random(9) .. "(" .. genExpr(depth - 1, vars, i) .. ")"
	end
end

local genBlock, genStmt

genBlock = function(depth: number, vars, indent: string, i: number, count: number?): string
	local localVars = table.clone(vars)
	local lines = {}
	local n = count or (1 + random(2))
	for s = 1, n do
		local text, declared = genStmt(depth, localVars, indent, i, s)
		if declared then
			localVars[#localVars + 1] = declared
		end
		if text ~= "" then
			lines[#lines + 1] = indent .. text
		end
	end
	return table.concat(lines, "\n")
end

genStmt = function(depth: number, vars, indent: string, i: number, seq: number): (string, string?)
	local choices = if depth <= 0 then 4 else 11
	local choice = random(choices)
	if choice == 1 then
		local name = freshName(i, "v" .. seq)
		local value = genExpr(if depth > 0 then 1 else 0, vars, i)
		return "local " .. name .. " = " .. value, name
	elseif choice == 2 then
		if #vars > 0 then
			local target = pick(vars)
			local op = pick({ "=", "+=", "*=", "..=" })
			if op == "..=" then
				return target .. " " .. op .. ' "x"', nil
			elseif op == "=" then
				return target .. " = " .. genExpr(0, vars, i), nil
			else
				return target .. " " .. op .. " " .. tostring(random(50)), nil
			end
		end
		local name = freshName(i, "a" .. seq)
		return "local " .. name .. " = " .. genExpr(0, vars, i), name
	elseif choice == 3 then
		local name = freshName(i, "c" .. seq)
		return "local " .. name .. " = print(" .. genExpr(1, vars, i) .. ")", name
	elseif choice == 4 then
		local a = freshName(i, "ma" .. seq)
		local b = freshName(i, "mb" .. seq)
		return "local "
			.. a
			.. ", "
			.. b
			.. " = "
			.. genExpr(0, vars, i)
			.. ", "
			.. genExpr(0, vars, i),
			a
	elseif choice == 5 then
		local bind = freshName(i, "ifb" .. seq)
		local isConst = chance(50)
		local kw = if isConst then "const" else "local"
		local init = genInit(depth - 1, vars, i)
		local bodyVars = withVar(vars, bind)
		local thenText = genBlock(depth - 1, bodyVars, indent .. "\t", i, 1 + random(2))
		local out = "if " .. kw .. " " .. bind .. " = " .. init .. " then"
		if thenText ~= "" then
			out ..= "\n" .. thenText
		end
		if chance(40) then
			local bind2 = freshName(i, "eib" .. seq)
			local kw2 = pick({ "local", "const" })
			local init2 = genInit(depth - 1, vars, i)
			local elseIfText = genBlock(depth - 1, withVar(vars, bind2), indent .. "\t", i, 1 + random(2))
			out ..= "\n" .. indent .. "elseif " .. kw2 .. " " .. bind2 .. " = " .. init2 .. " then"
			if elseIfText ~= "" then
				out ..= "\n" .. elseIfText
			end
		end
		if chance(50) then
			local elseText = genBlock(depth - 1, vars, indent .. "\t", i, 1)
			out ..= "\n" .. indent .. "else"
			if elseText ~= "" then
				out ..= "\n" .. elseText
			end
		end
		return out .. "\n" .. indent .. "end", nil
	elseif choice == 6 then
		local bind = freshName(i, "wb" .. seq)
		local isConst = chance(50)
		local kw = if isConst then "const" else "local"
		local init = genInit(depth - 1, vars, i)
		local bodyVars = withVar(vars, bind)
		local bodyText = genBlock(depth - 1, bodyVars, indent .. "\t", i, 1 + random(2))
		local loopLine = if chance(50)
			then "if " .. genExpr(1, bodyVars, i) .. " then break end"
			else "if " .. genExpr(1, bodyVars, i) .. " then continue end"
		local out = "while " .. kw .. " " .. bind .. " = " .. init .. " do"
		if bodyText ~= "" then
			out ..= "\n" .. bodyText
		end
		out ..= "\n" .. indent .. "\t" .. loopLine
		return out .. "\n" .. indent .. "end", nil
	elseif choice == 7 then
		local name = freshName(i, "ie" .. seq)
		local bind = freshName(i, "ieb" .. seq)
		local kw = if chance(50) then "const" else "local"
		local init = genInit(depth - 1, vars, i)
		local thenVal = genExpr(depth - 1, withVar(vars, bind), i)
		local expr = "if " .. kw .. " " .. bind .. " = " .. init .. " then " .. thenVal
		if chance(40) then
			local bind2 = freshName(i, "iee" .. seq)
			local kw2 = pick({ "local", "const" })
			expr ..= " elseif " .. kw2 .. " " .. bind2 .. " = " .. genInit(depth - 1, vars, i) .. " then " .. genExpr(depth - 1, withVar(vars, bind2), i)
		end
		local elseVal = genExpr(depth - 1, vars, i)
		return "local " .. name .. " = " .. expr .. " else " .. elseVal, name
	elseif choice == 8 then
		local cond = genExpr(depth - 1, vars, i)
		local thenText = genBlock(depth - 1, vars, indent .. "\t", i, 1)
		local out = "if " .. cond .. " then"
		if thenText ~= "" then
			out ..= "\n" .. thenText
		end
		if chance(40) then
			local elseText = genBlock(depth - 1, vars, indent .. "\t", i, 1)
			out ..= "\n" .. indent .. "else"
			if elseText ~= "" then
				out ..= "\n" .. elseText
			end
		end
		return out .. "\n" .. indent .. "end", nil
	elseif choice == 9 then
		local body = genBlock(depth - 1, vars, indent .. "\t", i, 1)
		return "do\n" .. body .. "\n" .. indent .. "end", nil
	elseif choice == 10 then
		local loopVar = freshName(i, "lv" .. seq)
		local body = genBlock(depth - 1, withVar(vars, loopVar), indent .. "\t", i, 1)
		return "for " .. loopVar .. " = 1, 3 do\n" .. body .. "\n" .. indent .. "end", nil
	else
		local fnName = freshName(i, "fn" .. seq)
		local param = freshName(i, "pm" .. seq)
		local body = genBlock(depth - 1, withVar(vars, param), indent .. "\t", i, 1)
		local returnLine = indent .. "\treturn " .. param
		local out = "local function " .. fnName .. "(" .. param .. ")"
		if body ~= "" then
			out ..= "\n" .. body
		end
		out ..= "\n" .. returnLine .. "\n" .. indent .. "end"
		return out, fnName
	end
end

local function genProgram(i: number): string
	local lines = {}
	local mode = ((i - 1) % 6) + 1
	if mode == 1 then
		lines[1] = "local seed" .. i .. " = load" .. i .. "(" .. i .. ")"
		lines[2] = "if local v" .. i .. " = seed" .. i .. " then"
		lines[3] = "\tprint(v" .. i .. ")"
		lines[4] = "end"
	elseif mode == 2 then
		lines[1] = "if const v" .. i .. " = load" .. i .. "(" .. i .. ") then"
		lines[2] = "\tprint(v" .. i .. ")"
		lines[3] = "end"
	elseif mode == 3 then
		lines[1] = "local outer" .. i .. " = { seed = " .. i .. " }"
		lines[2] = "if local v" .. i .. " = outer" .. i .. " then"
		lines[3] = "\tprint(v" .. i .. ".seed)"
		lines[4] = "elseif const w" .. i .. " = get" .. i .. "(" .. i .. ") then"
		lines[5] = "\tprint(w" .. i .. ")"
		lines[6] = "else"
		lines[7] = "\tprint(outer" .. i .. ")"
		lines[8] = "end"
	elseif mode == 4 then
		lines[1] = "while local v" .. i .. " = next" .. i .. "(" .. i .. ") do"
		lines[2] = "\tprint(v" .. i .. ")"
		lines[3] = "\tif v" .. i .. " == nil then break end"
		lines[4] = "end"
	elseif mode == 5 then
		lines[1] = "while const v" .. i .. " = next" .. i .. "(" .. i .. ") do"
		lines[2] = "\tif v" .. i .. " then continue end"
		lines[3] = "\tprint(v" .. i .. ")"
		lines[4] = "end"
	else
		lines[1] = "local r"
			.. i
			.. " = if local a"
			.. i
			.. " = f"
			.. i
			.. "("
			.. i
			.. ") then a"
			.. i
			.. " elseif const b"
			.. i
			.. " = g"
			.. i
			.. "("
			.. i
			.. ") then b"
			.. i
			.. " else "
			.. i
	end
	local extra = genBlock(2, {}, "", i, 1 + random(2))
	if extra ~= "" then
		lines[#lines + 1] = extra
	end
	return "-- case " .. i .. "\n" .. table.concat(lines, "\n")
end

-- Tree range validation ------------------------------------------------------
local function buildLineStarts(source: string)
	local starts = { 1 }
	local pos = 1
	while true do
		local nl = string.find(source, "\n", pos, true)
		if not nl then
			break
		end
		starts[#starts + 1] = nl + 1
		pos = nl + 1
	end
	return starts
end

local function positionAt(starts, offset: number)
	local low, high = 1, #starts
	while low < high do
		local mid = (low + high + 1) // 2
		if starts[mid] <= offset then
			low = mid
		else
			high = mid - 1
		end
	end
	return low - 1, offset - starts[low]
end

local function validateTree(doc)
	local starts = buildLineStarts(doc.source)
	local nodeCount = 0
	local ok = true
	Walk.walk(doc.root, function(node)
		nodeCount += 1
		local s, e = node.startIndex, node.endIndex
		if type(s) ~= "number" or type(e) ~= "number" or s < 1 or e > #doc.source or e < s - 1 then
			ok = false
			suite:fail("invalid range " .. tostring(node.kind) .. " " .. tostring(s) .. ".." .. tostring(e))
			return
		end
		local beginLine, beginCol = positionAt(starts, s)
		local endLine, endCol = positionAt(starts, e + 1)
		local loc = node.location
		if not loc or loc.begin.line ~= beginLine or loc.begin.column ~= beginCol or loc.end_.line ~= endLine or loc.end_.column ~= endCol then
			ok = false
			suite:fail(
				"location mismatch: "
					.. tostring(node.kind)
					.. " range "
					.. s
					.. ".."
					.. e
					.. " source:\n"
					.. doc.source
			)
		end
	end)
	return ok, nodeCount
end

local function exercise(doc)
	doc:Globals()
	doc:Functions()
	doc:Calls()
	doc:Requires()
	doc:UnusedVariables()
	doc:Audit()
	doc:Complexity()
	doc:RunRules()
	local bindings = doc:Find(E.Expressions.ConditionalBinding)
	if #bindings > 0 then
		local binding = bindings[1]
		doc:Parent(binding)
		doc:Text(binding)
		local loc = binding.location
		doc:At(loc.begin.line, loc.begin.column)
	end
	return #bindings
end

-- 1) Thousands of unique generated programs ----------------------------------
local programs = 5000
local seen = {}
local uniqueCount = 0
local totalNodes = 0
local totalBindings = 0
local failuresBefore = suite.failed
for i = 1, programs do
	local source = genProgram(i)
	if not seen[source] then
		seen[source] = true
		uniqueCount += 1
	end
	local doc = LewaParser.Parse(source)
	if not doc.ok then
		suite:fail("program " .. i .. " failed to parse: " .. tostring(doc.errors[1] and doc.errors[1].message) .. "\n" .. source)
		break
	end
	suite.passed += 1
	local bindingCount = #doc:Find(E.Expressions.ConditionalBinding)
	if bindingCount < 1 then
		suite:fail("program " .. i .. " has no conditional binding\n" .. source)
		break
	end
	totalBindings += bindingCount
	local unparsed = doc:Unparse()
	local doc2 = LewaParser.Parse(unparsed)
	if not doc2.ok then
		suite:fail("program " .. i .. " unparse failed to reparse: " .. tostring(doc2.errors[1] and doc2.errors[1].message) .. "\nSOURCE:\n" .. source .. "\nUNPARSED:\n" .. unparsed)
		break
	end
	suite.passed += 1
	if doc2:Unparse() ~= unparsed then
		suite:fail("program " .. i .. " unparse unstable\nSOURCE:\n" .. source .. "\nUNPARSED:\n" .. unparsed .. "\nAGAIN:\n" .. doc2:Unparse())
		break
	end
	suite.passed += 1
	local ok, count = validateTree(doc)
	if ok then
		suite.passed += 1
	else
		break
	end
	suite:check(validateTree(doc2), "unparsed tree valid " .. i)
	totalNodes += count
	local ok2, err = pcall(function()
		exercise(doc)
		exercise(doc2)
	end)
	if not ok2 then
		suite:fail("program " .. i .. " analysis threw: " .. tostring(err) .. "\n" .. source)
		break
	end
	suite.passed += 1
	if suite.failed > failuresBefore + 5 then
		break
	end
end
suite:eq(uniqueCount, programs, "all generated programs are unique")

-- 2) Weird but valid scripts ---------------------------------------------------
local weird = {
	"if local x=1 then end",
	"if local x = f() then; end;",
	"while local x = f() do end",
	"while const y = f() do end",
	"if local\nx = 1 then\nreturn x\nend",
	"if -- comment\nlocal x = 1 --[[inline]] then print(x) end",
	"if local x = f() --[[c]] then print(x) end",
	"if local x = [==[end then local]==] then print(x) end",
	'if local x = "if local y = 1 then end" then print(x) end',
	"if local x = `value {1 + 2}` then print(x) end",
	"if local x = 0x10 + 0b101 + 1_000 then print(x) end",
	"if local x = nil then end",
	"if local x = false then end",
	"if local x = true then return x end",
	"if local x = {} then return x end",
	"if local x = { 1, a = 2, [3] = 4 } then return x end",
	"if local x = function() return 1 end then return x() end",
	"if local x = function<T>(a: T): T return a end then return x(1) end",
	"if local x = if a then b else c then return x end",
	"if local x = (if local y = f() then y else 0) then return x end",
	"if local x: number = f() then return x end",
	"if local x: number? = f() then return x end",
	"if local x: (number | string)? = f() then return x end",
	"if local x: { number } = t then return x[1] end",
	"if local x: { [string]: number } = t then return x.a end",
	"if local x: (a: number) -> string = f then return x(1) end",
	"if local x: typeof(t) = t then return x end",
	"while local x: string? = reader:read() do print(x) end",
	"if local x = (f() :: any) then return x end",
	"if local x = a.b.c().d[e]:f{1} then return x end",
	"if local x = f'str' then return x end",
	"if local x = f{1} then return x end",
	"if local x = -y ^ 2 then return x end",
	"if local x = not not y then return x end",
	"if local x = #t + 1 then return x end",
	"if local x = ... then return x end",
	"local function v(...) if local x = ... then return x end end return v",
	"local x = 1 if local x = x then print(x) end print(x)",
	"local x = { next = 1 } while local x = x.next do print(x) end",
	"if local x = 1 then local x = 2; x = 3 end",
	"if const x = 1 then local x = 2; x = 3 end",
	"if local x = 1 then x += 1; x = x * 2 end",
	"if local x = 1 then x, y = 1, 2 end",
	"if const x = 1 then x, y = 1, 2 end",
	"if const t = {} then t.a = 1; t.a += 1; t:m() end",
	"if local x = f() then return else return end",
	"while local x = next() do continue end",
	"while local x = next() do if x then break end end",
	"while local x = next() do local x = x end",
	"if local x = f() then local x = x + 1 return x end",
	"if local x = f() then if local y = g() then return x, y end end",
	"if a then elseif local b = f() then print(b) end",
	"if local a = f() then print(a) elseif b then print(b) end",
	"if local a = f() then elseif const b = g() then else end",
	"if const then print(const) end",
	"while const do break end",
	"if const() then end",
	"if const.field then end",
	"if const ~= nil and const > 0 then end",
	"local const = 1 if const then print(const) end",
	"local const = 1 while const do break end",
	"if local const = f() then const = 2 print(const) end",
	"if const const = f() then print(const) end",
	"if local _ = f() then print(_) end",
	"if local self = f() then return self end",
	"local t = {} function t:m() if local self = self then return self end end return t",
	"if local x = 1 then return x elseif local y = 2 then return y elseif local z = 3 then return z else return 0 end",
	"local v = if local x = 1 then x elseif const y = 2 then y else 0",
	"local v = (if local x = 1 then x else 0) + 1",
	"local t = { if local x = f() then x else 0 }",
	"print(if local x = f() then x else 0)",
	"local a, b, c = if local x = f() then x else 0, if const y = g() then y else 0, 1",
	"if local x = f() then return x end print(1)",
	"if local x = f() then return end; print(1)",
	"if local x = f() then return x end -- trailing",
	"-- leading\nif local x = f() then\n\t-- inside\n\treturn x\nend",
	"if\r\nlocal x = f()\r\nthen\r\nprint(x)\r\nend",
	"if local x = f() then\n\n\nend",
	"while local x = f() do\n\n\tbreak\nend",
	"if local\tx\t=\tf()\tthen\tprint(x)\tend",
	"if local x = 1 then return `{x}` end",
	"if local x = f() then return `nested {`inner {x}`}` end",
	"local function f() while local x = g() do if x then return x end end end return f",
	"repeat local x = f() until x",
	"for i = 1, 3 do if local x = f(i) then print(x) end end",
	"local x = 1 do if local x = x then print(x) end end print(x)",
	"if local x = f() then print(x) end if local x = g() then print(x) end",
}

local weirdFailures = suite.failed
for i, source in ipairs(weird) do
	local doc, err = LewaParser.Parse(source), nil
	if not doc.ok then
		suite:fail("weird script " .. i .. " failed: " .. tostring(doc.errors[1] and doc.errors[1].message) .. "\n" .. source)
	else
		suite.passed += 1
		local unparsed = doc:Unparse()
		local doc2 = LewaParser.Parse(unparsed)
		if not doc2.ok then
			suite:fail("weird script " .. i .. " unparse failed: " .. tostring(doc2.errors[1] and doc2.errors[1].message) .. "\n" .. source .. "\n" .. unparsed)
		else
			suite.passed += 1
			if doc2:Unparse() ~= unparsed then
				suite:fail("weird script " .. i .. " unparse unstable\n" .. source .. "\n" .. unparsed)
			else
				suite.passed += 1
			end
		end
		if validateTree(doc) then
			suite.passed += 1
		end
		local ok, err2 = pcall(exercise, doc)
		if not ok then
			suite:fail("weird script " .. i .. " analysis threw: " .. tostring(err2) .. "\n" .. source)
		else
			suite.passed += 1
		end
	end
	if suite.failed > weirdFailures + 10 then
		break
	end
end

-- Deep nesting and long elseif chains -----------------------------------------
do
	local depth = 30
	local src = ""
	for d = 1, depth do
		src ..= string.rep("\t", d - 1)
			.. "if local x"
			.. d
			.. " = f("
			.. d
			.. ") then\n"
	end
	src ..= string.rep("\t", depth) .. "return x" .. depth .. "\n"
	for d = depth, 1, -1 do
		src ..= string.rep("\t", d - 1) .. "end\n"
	end
	local doc = LewaParser.Parse(src)
	suite:check(doc.ok, "deep conditional binding nesting parses")
	if doc.ok then
		suite:check(validateTree(doc), "deep nesting tree valid")
		suite:check(LewaParser.Parse(doc:Unparse()).ok, "deep nesting unparse reparses")
		exercise(doc)
	end

	local chain = { "if local x1 = f(1) then return x1" }
	for n = 2, 30 do
		chain[#chain + 1] = "elseif local x" .. n .. " = f(" .. n .. ") then return x" .. n
	end
	chain[#chain + 1] = "else return 0 end"
	local chainSrc = table.concat(chain, " ")
	local chainDoc = LewaParser.Parse(chainSrc)
	suite:check(chainDoc.ok, "long elseif chain parses")
	suite:eq(#chainDoc.root.statements[1].elseIfs, 29, "long elseif count")
	suite:check(validateTree(chainDoc), "long elseif tree valid")
	suite:check(LewaParser.Parse(chainDoc:Unparse()).ok, "long elseif unparse reparses")
end

-- 3) Mutations must never throw or hang --------------------------------------
local alphabet = "abcxyz0123(){}[]=+-*/%^#.,;:'\"`\\\n <>~!?|&@"
local mutations = 2500
for i = 1, mutations do
	local base = genProgram(random(programs))
	local mutated
	local mode = random(4)
	if mode == 1 then
		local cut = random(#base)
		mutated = string.sub(base, 1, cut - 1) .. string.sub(base, cut + 1 + random(3))
	elseif mode == 2 then
		local cut = random(#base)
		local ch = string.sub(alphabet, random(#alphabet), random(#alphabet))
		mutated = string.sub(base, 1, cut) .. ch .. string.sub(base, cut + 1)
	elseif mode == 3 then
		local a = random(#base)
		local b = math.min(#base, a + random(25))
		mutated = string.sub(base, a, b)
	else
		local pieces = {}
		for j = 1, random(20) do
			local idx = random(#alphabet)
			pieces[j] = string.sub(alphabet, idx, idx)
		end
		mutated = table.concat(pieces)
	end
	local ok, doc = pcall(LewaParser.Parse, mutated)
	if not ok then
		suite:fail("mutation " .. i .. " threw: " .. tostring(doc) .. "\nINPUT:\n" .. mutated)
		break
	end
	if type(doc) ~= "table" or type(doc.root) ~= "table" or type(doc.errors) ~= "table" then
		suite:fail("mutation " .. i .. " returned bad doc")
		break
	end
	local ok2, err = pcall(function()
		doc:Globals()
		doc:UnusedVariables()
		doc:Audit()
		doc:Complexity()
		doc:Requires()
		doc:RunRules()
		doc:Unparse()
		validateTree(doc)
	end)
	if not ok2 then
		suite:fail("mutation " .. i .. " analysis threw: " .. tostring(err) .. "\nINPUT:\n" .. mutated)
		break
	end
	suite.passed += 1
end

print(string.format(
	"conditional programs: %d unique, total nodes checked: %d, bindings: %d, mutations: %d, weird scripts: %d",
	uniqueCount,
	totalNodes,
	totalBindings,
	mutations,
	#weird
))
assert(suite:report())
