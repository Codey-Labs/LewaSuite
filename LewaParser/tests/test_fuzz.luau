local Harness = require("./harness")
local LewaParser = Harness.LoadMain()
local E = LewaParser.Enums

local suite = Harness.suite("fuzz")

-- Deterministic random generator (Park-Miller LCG) --------------------------
local state = 987654321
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

local names = { "a", "b", "c", "value", "total", "item", "result", "x", "y", "node" }
local globals = { "print", "warn", "table", "math", "string", "tick" }

local genExpr, genStmt, genType, genBlock

genType = function(depth: number): string
	local options = 7
	if depth <= 0 then
		options = 3
	end
	local choice = random(options)
	if choice == 1 then
		return pick({ "number", "string", "boolean", "any", "nil", "unknown" })
	elseif choice == 2 then
		return pick({ "number", "string" })
	elseif choice == 3 then
		return pick({ "true", "false", '"literal"' })
	elseif choice == 4 then
		return "{" .. genType(depth - 1) .. "}"
	elseif choice == 5 then
		return "{ " .. pick(names) .. ": " .. genType(depth - 1) .. ", [string]: " .. genType(depth - 1) .. " }"
	elseif choice == 6 then
		return chooseOption and "" or ("(" .. genType(depth - 1) .. " | " .. genType(depth - 1) .. ")?")
	else
		local args = {}
		for i = 1, random(2) do
			args[i] = genType(depth - 1)
		end
		return "Array<" .. table.concat(args, ", ") .. ">"
	end
end

genExpr = function(depth: number): string
	local choice = random(if depth <= 0 then 5 else 13)
	if choice == 1 then
		return tostring(random(1000))
	elseif choice == 2 then
		return pick({ '"hello"', "'world'", '"a\\nb"', "[[long]]" })
	elseif choice == 3 then
		return pick(names)
	elseif choice == 4 then
		return pick({ "true", "false", "nil" })
	elseif choice == 5 then
		return pick(globals)
	elseif choice == 6 then
		return "(" .. genExpr(depth - 1) .. " " .. pick({ "+", "-", "*", "/", "//", "%", "^", "..", "==", "~=", "<", "<=", ">", ">=", "and", "or" }) .. " " .. genExpr(depth - 1) .. ")"
	elseif choice == 7 then
		return pick({ "- ", "not ", "# " }) .. genExpr(depth - 1)
	elseif choice == 8 then
		local items = {}
		for i = 1, random(3) do
			local kind = random(3)
			if kind == 1 then
				items[i] = genExpr(depth - 1)
			elseif kind == 2 then
				items[i] = pick(names) .. " = " .. genExpr(depth - 1)
			else
				items[i] = "[ " .. genExpr(depth - 1) .. " ] = " .. genExpr(depth - 1)
			end
		end
		return "{ " .. table.concat(items, ", ") .. " }"
	elseif choice == 9 then
		return pick(names) .. pick({ "(", ":" .. pick(names) .. "(", ".field(", "[ " .. genExpr(depth - 1) .. " ](" }) .. (if chance(50) then genExpr(depth - 1) .. ", " .. genExpr(depth - 1) else genExpr(depth - 1)) .. ")"
	elseif choice == 10 then
		return "function(" .. pick(names) .. ": number" .. (if chance(30) then ", ...: string" else "") .. ") return " .. genExpr(depth - 1) .. " end"
	elseif choice == 11 then
		return "if " .. genExpr(depth - 1) .. " then " .. genExpr(depth - 1) .. (if chance(40) then " elseif " .. genExpr(depth - 1) .. " then " .. genExpr(depth - 1) else "") .. " else " .. genExpr(depth - 1)
	elseif choice == 12 then
		return "(" .. genExpr(depth - 1) .. " :: " .. genType(depth - 1) .. ")"
	else
		return "`text {" .. genExpr(depth - 1) .. "} more {`inner {" .. genExpr(depth - 1) .. "}`}`"
	end
end

genStmt = function(depth: number): string
	local choices = if depth <= 0 then 6 else 16
	local choice = random(choices)
	if choice == 1 then
		local typed = chance(30)
		return "local " .. pick(names) .. (if typed then ": " .. genType(depth - 1) else "") .. " = " .. genExpr(depth - 1)
	elseif choice == 2 then
		return "local " .. pick(names) .. ", " .. pick(names) .. " = " .. genExpr(depth - 1) .. ", " .. genExpr(depth - 1)
	elseif choice == 3 then
		return pick(names) .. " = " .. genExpr(depth - 1)
	elseif choice == 4 then
		return pick(names) .. " " .. pick({ "+=", "-=", "*=", "/=", "//=", "%=", "^=", "..=" }) .. " " .. genExpr(depth - 1)
	elseif choice == 5 then
		return pick(globals) .. "(" .. genExpr(depth - 1) .. ")"
	elseif choice == 6 then
		if chance(50) then
			return "return " .. genExpr(depth - 1)
		end
		return pick({ "return", "break", "continue" })
	elseif choice == 7 then
		local out = "if " .. genExpr(depth - 1) .. " then\n" .. genBlock(depth - 1)
		if chance(50) then
			out ..= "\nelseif " .. genExpr(depth - 1) .. " then\n" .. genBlock(depth - 1)
		end
		if chance(50) then
			out ..= "\nelse\n" .. genBlock(depth - 1)
		end
		return out .. "\nend"
	elseif choice == 8 then
		return "for i = 1, " .. genExpr(depth - 1) .. (if chance(30) then ", 2" else "") .. " do\n" .. genBlock(depth - 1) .. "\nend"
	elseif choice == 9 then
		return "for k, v in " .. genExpr(depth - 1) .. " do\n" .. genBlock(depth - 1) .. "\nend"
	elseif choice == 10 then
		return "while " .. genExpr(depth - 1) .. " do\n" .. genBlock(depth - 1) .. "\nend"
	elseif choice == 11 then
		return "repeat\n" .. genBlock(depth - 1) .. "\nuntil " .. genExpr(depth - 1)
	elseif choice == 12 then
		return "do\n" .. genBlock(depth - 1) .. "\nend"
	elseif choice == 13 then
		return "local function " .. pick(names) .. "(" .. pick(names) .. (if chance(30) then ": " .. genType(depth - 1) else "") .. ")\n" .. genBlock(depth - 1) .. "\nend"
	elseif choice == 14 then
		return "function " .. pick(names) .. (if chance(40) then "." .. pick(names) elseif chance(20) then ":" .. pick(names) else "") .. "(" .. pick(names) .. ")\n" .. genBlock(depth - 1) .. "\nend"
	elseif choice == 15 then
		return (if chance(20) then "export " else "") .. "type T" .. random(100) .. (if chance(30) then "<T>" else "") .. " = " .. genType(depth - 1)
	else
		return pick({ "obj.field = " .. genExpr(depth - 1), "t[k] = " .. genExpr(depth - 1), "(f or print)(" .. genExpr(depth - 1) .. ")" })
	end
end

genBlock = function(depth: number): string
	local lines = {}
	for i = 1, random(3) do
		lines[i] = genStmt(depth)
	end
	return table.concat(lines, "\n")
end

-- Position validation for every node -----------------------------------------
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
	-- Binary search for the last line start <= offset.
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

local Children = Harness.loadFile("Doc/Children")
local Walk = Harness.loadFile("Doc/Walk")

local function validateTree(doc)
	local starts = buildLineStarts(doc.source)
	local nodeCount = 0
	local ok = true
	Walk.walk(doc.root, function(node)
		nodeCount += 1
		local s, e = node.startIndex, node.endIndex
		if type(s) ~= "number" or type(e) ~= "number" or s < 1 or e > #doc.source or e < s - 1 then
			ok = false
			suite:fail("invalid range: " .. tostring(node.kind) .. " " .. tostring(s) .. ".." .. tostring(e) .. " source length " .. #doc.source)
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
					.. " expected "
					.. beginLine
					.. ":"
					.. beginCol
					.. "-"
					.. endLine
					.. ":"
					.. endCol
					.. " got "
					.. tostring(loc and loc.begin.line)
					.. ":"
					.. tostring(loc and loc.begin.column)
					.. "-"
					.. tostring(loc and loc.end_.line)
					.. ":"
					.. tostring(loc and loc.end_.column)
			)
		end
	end)
	return ok, nodeCount
end

local function exercise(doc, label)
	-- Analysis entry points must run without error on every generated doc.
	doc:Globals()
	doc:Functions()
	doc:Calls()
	doc:Requires()
	doc:UnusedVariables()
	doc:Audit()
	doc:Complexity()
	doc:Find(E.Statements.Local)
	doc:Find({ E.Expressions.Call, E.Expressions.Binary })
	doc:Parent(doc.root.statements[1] or doc.root)
	if doc.root.statements[1] then
		doc:Text(doc.root.statements[1])
		local loc = doc.root.statements[1].location
		doc:At(loc.begin.line, loc.begin.column)
	end
end

-- 1) Generated valid programs ------------------------------------------------
local programs = 2500
local totalNodes = 0
local failuresBefore = suite.failed
for i = 1, programs do
	local source = genBlock(2)
	local doc = LewaParser.Parse(source)
	if not doc.ok then
		suite:fail("generated program " .. i .. " failed to parse: " .. tostring(doc.errors[1] and doc.errors[1].message) .. "\n" .. source)
		break
	end
	suite.passed += 1
	local unparsed = doc:Unparse()
	local doc2 = LewaParser.Parse(unparsed)
	if not doc2.ok then
		suite:fail("generated program " .. i .. " unparse failed to reparse: " .. tostring(doc2.errors[1] and doc2.errors[1].message) .. "\nSOURCE:\n" .. source .. "\nUNPARSED:\n" .. unparsed)
		break
	end
	suite.passed += 1
	if doc2:Unparse() ~= unparsed then
		suite:fail("generated program " .. i .. " unparse unstable\nSOURCE:\n" .. source .. "\nUNPARSED:\n" .. unparsed .. "\nAGAIN:\n" .. doc2:Unparse())
		break
	end
	suite.passed += 1
	local ok, count = validateTree(doc)
	if ok then
		suite.passed += 1
	end
	totalNodes += count
	exercise(doc, "gen" .. i)
	exercise(doc2, "gen2_" .. i)
	if suite.failed > failuresBefore + 5 then
		break
	end
end

-- 2) Mutated inputs: parser must never throw or hang -------------------------
local alphabet = "abcxyz0123(){}[]=+-*/%^#.,;:'\"`\\\n <>~!?|&@"
local mutations = 3000
local mutationFailures = suite.failed
for i = 1, mutations do
	local base = genBlock(1)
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
		local b = math.min(#base, a + random(20))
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
		doc:Unparse()
		validateTree(doc)
	end)
	if not ok2 then
		suite:fail("mutation " .. i .. " analysis threw: " .. tostring(err) .. "\nINPUT:\n" .. mutated)
		break
	end
	suite.passed += 1
	if suite.failed > mutationFailures + 5 then
		break
	end
end

-- 3) Random expression depth / precedence checks -----------------------------
for i = 1, 1000 do
	local expr = genExpr(3)
	local source = "local x = " .. expr
	local doc = LewaParser.Parse(source)
	if not doc.ok then
		suite:fail("random expr " .. i .. " failed: " .. tostring(doc.errors[1] and doc.errors[1].message) .. "\n" .. source)
		break
	end
	local unparsed = doc:Unparse()
	local doc2 = LewaParser.Parse(unparsed)
	if not doc2.ok then
		suite:fail("random expr " .. i .. " unparse failed: " .. tostring(doc2.errors[1] and doc2.errors[1].message) .. "\n" .. source .. "\n" .. unparsed)
		break
	end
	suite.passed += 1
end

print(string.format("generated programs: %d, total nodes checked: %d, mutations: %d, random exprs: 1000", programs, totalNodes, mutations))
assert(suite:report())
