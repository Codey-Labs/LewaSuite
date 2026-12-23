--!strict
--!optimize 2
--[[
????????????????????????????????????????????????????????????????????????????????
?  LewaBox.Parser                                                            ?
?  Static analysis utilities for sandboxed code. Uses the built-in ParserCore ?
?  to analyze code without executing it. Returns (success, result) pairs.     ?
?  proper error handling.                                                    ?
?  Now a class-based system with configurable safe AND dangerous functions.   ?
????????????????????????????????????????????????????????????????????????????????
--]]

local Types = require(script.Parent:WaitForChild("Types"))
local ParserCore = require(script.Parent:WaitForChild("ParserCore"))

type Sandbox = any
type Enums = Types.Enums

local Parser = {}
Parser.__index = Parser

-- ??? Default safe functions ???????????????????????????????????????????????????

local DEFAULT_SAFE_FUNCTIONS = {
	-- Safe globals
	["print"] = true,
	["math"] = true,
	["string"] = true,
	["table"] = true,
	["tonumber"] = true,
	["tostring"] = true,
	["type"] = true,
	["typeof"] = true,
	["select"] = true,
	["unpack"] = true,
	["pairs"] = true,
	["ipairs"] = true,
	["next"] = true,
	["rawget"] = true,
	["rawset"] = true,
	["rawequal"] = true,
	["assert"] = true,
	["error"] = true,
	["pcall"] = true,
	["xpcall"] = true,

	-- Safe Roblox services
	["game"] = true,
	["workspace"] = true,
	["players"] = true,
	["ReplicatedStorage"] = true,
	["ServerScriptService"] = true,
	["StarterGui"] = true,
	["StarterPack"] = true,
	["Lighting"] = true,
	["SoundService"] = true,
	["RunService"] = true,
	["TweenService"] = true,
	["UserInputService"] = true,
	["ContextActionService"] = true,
	["CollectionService"] = true,
	["Debris"] = true,

	-- Safe functions
	["require"] = true,
	["wait"] = true,
	["delay"] = true,
	["spawn"] = true,
	["task"] = true,
}

-- ??? Default dangerous functions ??????????????????????????????????????????????

local DEFAULT_DANGEROUS_FUNCTIONS = {
	["loadstring"] = true,
	["getfenv"] = true,
	["setfenv"] = true,
	["require"] = true,
	["os.execute"] = true,
	["os.remove"] = true,
	["os.rename"] = true,
	["debug.getinfo"] = true,
	["debug.setupvalue"] = true,
	["debug.getupvalue"] = true,
	["debug.traceback"] = true,
	["debug.getinfo"] = true,
	["debug.getregistry"] = true,
	["debug.getmetatable"] = true,
	["debug.setmetatable"] = true,
	["debug.getupvalue"] = true,
	["debug.setupvalue"] = true,
	["debug.getuservalue"] = true,
	["debug.setuservalue"] = true,
	["debug.upvalueid"] = true,
	["debug.upvaluejoin"] = true,
}

-- ??? Constructor ?????????????????????????????????????????????????????????????

function Parser.new(sandbox: Sandbox): Types.Parser
	local self = setmetatable({}, Parser)
	self._sandbox = sandbox
	self._safeFunctions = table.clone(DEFAULT_SAFE_FUNCTIONS)
	self._dangerousFunctions = table.clone(DEFAULT_DANGEROUS_FUNCTIONS)
	return self :: any
end

-- ??? Safe Functions Configuration ?????????????????????????????????????????????

function Parser:SetSafe(name: string): Types.Parser
	self._safeFunctions[name] = true
	return self
end

function Parser:SetSafeTable(table: { [string]: boolean }): Types.Parser
	for name, safe in pairs(table) do
		self._safeFunctions[name] = safe
	end
	return self
end

function Parser:SetSafeModule(module: { [string]: any }): Types.Parser
	for name in pairs(module) do
		self._safeFunctions[name] = true
	end
	return self
end

function Parser:RemoveSafe(name: string): Types.Parser
	self._safeFunctions[name] = nil
	return self
end

function Parser:IsSafe(name: string): boolean
	return self._safeFunctions[name] == true
end

function Parser:GetSafeFunctions(): { [string]: boolean }
	return table.clone(self._safeFunctions)
end

-- ??? Dangerous Functions Configuration ?????????????????????????????????????????

function Parser:SetDangerous(name: string): Types.Parser
	self._dangerousFunctions[name] = true
	return self
end

function Parser:SetDangerousTable(table: { [string]: boolean }): Types.Parser
	for name, dangerous in pairs(table) do
		self._dangerousFunctions[name] = dangerous
	end
	return self
end

function Parser:RemoveDangerous(name: string): Types.Parser
	self._dangerousFunctions[name] = nil
	return self
end

function Parser:IsDangerous(name: string): boolean
	return self._dangerousFunctions[name] == true
end

function Parser:GetDangerousFunctions(): { [string]: boolean }
	return table.clone(self._dangerousFunctions)
end

function Parser:ClearDangerous(): Types.Parser
	self._dangerousFunctions = {}
	return self
end

function Parser:SetDefaultDangerous(): Types.Parser
	self._dangerousFunctions = table.clone(DEFAULT_DANGEROUS_FUNCTIONS)
	return self
end

-- ??? Internal Methods ?????????????????????????????????????????????????????????

function Parser:_isSafeFunctionName(name: string): boolean
	return self._safeFunctions[name] == true
end

function Parser:_isDangerousFunctionName(name: string): boolean
	return self._dangerousFunctions[name] == true
end

-- ??? Internal AST Walker ?????????????????????????????????????????????????????

local function walkAST(node: any, callback: (node: any, depth: number) -> (boolean?))
	local function walk(node: any, depth: number)
		if not node then return end

		local stop = callback(node, depth)
		if stop then return end

		local kind = node.kind
		local childDepth = depth
		if kind == "StatIf" or kind == "StatWhile" or kind == "StatRepeat" or kind == "StatFor" or kind == "StatForIn" or kind == "ExprFunction" then
			childDepth = depth + 1
		end

		if kind == "ExprInterpString" then
			for _, expr in ipairs(node.expressions or {}) do
				walk(expr, childDepth)
			end
		elseif kind == "StatBlock" then
			for _, child in ipairs(node.body or {}) do
				walk(child, childDepth)
			end
		elseif node.kind == "StatIf" then
			walk(node.condition, childDepth)
			walk(node.thenbody, childDepth)
			if node.elsebody then
				walk(node.elsebody, childDepth)
			end
		elseif node.kind == "StatWhile" or node.kind == "StatRepeat" then
			walk(node.condition, childDepth)
			walk(node.body, childDepth)
		elseif node.kind == "StatFor" then
			walk(node.from, childDepth)
			walk(node.to, childDepth)
			if node.step then walk(node.step, childDepth) end
			walk(node.body, childDepth)
		elseif node.kind == "StatForIn" then
			for _, value in ipairs(node.values or {}) do
				walk(value, childDepth)
			end
			walk(node.body, childDepth)
		elseif node.kind == "ExprFunction" then
			walk(node.body, childDepth)
		elseif node.kind == "StatLocalFunction" or node.kind == "StatFunction" then
			walk(node.func, childDepth)
		elseif node.kind == "StatExpr" then
			walk(node.expr, childDepth)
		elseif node.kind == "StatCompoundAssign" then
			walk(node.var, childDepth)
			walk(node.value, childDepth)
		elseif node.kind == "ExprIfElse" then
			walk(node.condition, childDepth)
			walk(node.trueExpr, childDepth)
			if node.hasElse and node.falseExpr then walk(node.falseExpr, childDepth) end
		elseif node.kind == "ExprInstantiate" then
			walk(node.expr, childDepth)
		elseif node.kind == "ExprCall" then
			walk(node.func, childDepth)
			for _, arg in ipairs(node.args or {}) do
				walk(arg, childDepth)
			end
		elseif node.kind == "ExprBinary" or node.kind == "ExprUnary" then
			if node.left then walk(node.left, childDepth) end
			if node.right then walk(node.right, childDepth) end
			if node.expr then walk(node.expr, childDepth) end
		elseif node.kind == "ExprTable" then
			for _, item in ipairs(node.items or {}) do
				if item.key then walk(item.key, childDepth) end
				if item.value then walk(item.value, childDepth) end
			end
		elseif node.kind == "ExprIndexName" or node.kind == "ExprIndexExpr" then
			walk(node.expr, childDepth)
			if node.index and type(node.index) ~= "string" then
				walk(node.index, childDepth)
			end
		elseif node.kind == "StatLocal" or node.kind == "StatAssign" then
			for _, value in ipairs(node.values or {}) do
				walk(value, childDepth)
			end
		elseif node.kind == "StatReturn" then
			for _, expr in ipairs(node.list or {}) do
				walk(expr, childDepth)
			end
		elseif node.kind == "ExprGroup" or node.kind == "ExprTypeAssertion" then
			if node.expr then walk(node.expr, childDepth) end
			if node.annotation then walk(node.annotation, childDepth) end
		end
	end

	walk(node, 0)
end

-- ??? Helper Functions ?????????????????????????????????????????????????????????

local function getFunctionName(node: any): string
	if node.kind == "StatFunction" then
		if node.name and node.name.kind == "ExprGlobal" then
			return node.name.name
		elseif node.name and node.name.kind == "ExprIndexName" then
			return node.name.index
		end
	elseif node.kind == "StatLocalFunction" then
		if node.name then
			return node.name.name
		end
	elseif node.kind == "ExprFunction" then
		return node.debugname or "<anonymous>"
	end
	return "<unknown>"
end

local function getExprName(node: any): string?
	if node.kind == "ExprGlobal" then
		return node.name
	elseif node.kind == "ExprLocal" then
		return node["local"] and node["local"].name or "<local>"
	elseif node.kind == "ExprIndexName" then
		local base = getExprName(node.expr)
		if base then
			return base .. (if node.op == 58 then ":" else ".") .. node.index
		end
		return node.index
	end
	return nil
end

local function getCalledFunctionName(node: any): string
	if node.kind == "ExprCall" then
		return getExprName(node.func) or "<unknown>"
	end
	return "<unknown>"
end

local function getVariableName(node: any): string?
	if node.kind == "ExprLocal" then
		return node["local"] and node["local"].name
	elseif node.kind == "ExprGlobal" then
		return node.name
	end
	return nil
end

-- ??? Internal Value Resolution ????????????????????????????????????????????????

function Parser:_resolveSimpleValue(node: any): any
	if node.kind == "ExprConstantNumber" then
		return node.value
	elseif node.kind == "ExprConstantInteger" then
		return node.value
	elseif node.kind == "ExprConstantString" then
		return node.value
	elseif node.kind == "ExprConstantBool" then
		return node.value
	elseif node.kind == "ExprConstantNil" then
		return nil
	elseif node.kind == "ExprTable" then
		local tbl = {}
		for _, item in ipairs(node.items or {}) do
			if item.kind == "List" then
				table.insert(tbl, self:_resolveSimpleValue(item.value) or "<unknown>")
			elseif item.kind == "Record" then
				local key = self:_resolveSimpleValue(item.key) or "?"
				tbl[key] = self:_resolveSimpleValue(item.value) or "<unknown>"
			elseif item.kind == "General" then
				local key = self:_resolveSimpleValue(item.key) or "?"
				tbl[key] = self:_resolveSimpleValue(item.value) or "<unknown>"
			end
		end
		return tbl
	else
		return nil
	end
end

function Parser:_generateValueCode(node: any): string?
	if node.kind == "ExprGroup" then
		local inner = self:_generateValueCode(node.expr)
		if inner then
			return "(" .. inner .. ")"
		end
	elseif node.kind == "ExprIndexName" then
		local base = self:_generateValueCode(node.expr)
		if base then
			return base .. "." .. node.index
		end
	elseif node.kind == "ExprIndexExpr" then
		local base = self:_generateValueCode(node.expr)
		local index = self:_generateValueCode(node.index)
		if base and index then
			return base .. "[" .. index .. "]"
		end
	elseif node.kind == "ExprLocal" then
		return node["local"] and node["local"].name
	elseif node.kind == "ExprGlobal" then
		return node.name
	elseif node.kind == "ExprConstantNumber" then
		return tostring(node.value)
	elseif node.kind == "ExprConstantInteger" then
		return tostring(node.value) .. "i"
	elseif node.kind == "ExprConstantString" then
		return string.format("%q", node.value)
	elseif node.kind == "ExprConstantBool" then
		return node.value and "true" or "false"
	elseif node.kind == "ExprConstantNil" then
		return "nil"
	elseif node.kind == "ExprTable" then
		local items = {}
		for _, item in ipairs(node.items or {}) do
			if item.kind == "List" then
				local val = self:_generateValueCode(item.value)
				if val then
					table.insert(items, val)
				else
					table.insert(items, "<unknown>")
				end
			elseif item.kind == "Record" then
				local key = self:_generateValueCode(item.key)
				local val = self:_generateValueCode(item.value)
				if key and val then
					table.insert(items, "[" .. key .. "] = " .. val)
				elseif key then
					table.insert(items, "[" .. key .. "] = <unknown>")
				end
			elseif item.kind == "General" then
				local key = self:_generateValueCode(item.key)
				local val = self:_generateValueCode(item.value)
				if key and val then
					table.insert(items, "[" .. key .. "] = " .. val)
				elseif key then
					table.insert(items, "[" .. key .. "] = <unknown>")
				end
			end
		end
		return "{" .. table.concat(items, ", ") .. "}"
	elseif node.kind == "ExprCall" then
		local funcName = nil
		if node.func.kind == "ExprGlobal" then
			funcName = node.func.name
		elseif node.func.kind == "ExprIndexName" then
			if node.func.op == 58 then
				local base = self:_generateValueCode(node.func.expr)
				if base then
					funcName = base .. ":" .. node.func.index
				else
					funcName = node.func.index
				end
			else
				funcName = node.func.index
			end
		end

		if funcName and not self:_isSafeFunctionName(funcName) then
			return nil
		end

		local func = self:_generateValueCode(node.func)
		if not func then
			return nil
		end

		local args = {}
		for _, arg in ipairs(node.args or {}) do
			local argCode = self:_generateValueCode(arg)
			if not argCode then
				return nil
			end
			table.insert(args, argCode)
		end

		return func .. "(" .. table.concat(args, ", ") .. ")"
	elseif node.kind == "ExprVarargs" then
		return "..."
	elseif node.kind == "ExprUnary" then
		local expr = self:_generateValueCode(node.expr)
		if not expr then
			return nil
		end

		local op = ""
		if node.op == 0 then
			op = "not "
		elseif node.op == 1 then
			op = "-"
		elseif node.op == 2 then
			op = "#"
		end

		return op .. expr
	elseif node.kind == "ExprBinary" then
		local left = self:_generateValueCode(node.left)
		local right = self:_generateValueCode(node.right)
		if not left or not right then
			return nil
		end

		local op = ""
		if node.op == 0 then op = " + "
		elseif node.op == 1 then op = " - "
		elseif node.op == 2 then op = " * "
		elseif node.op == 3 then op = " / "
		elseif node.op == 4 then op = " // "
		elseif node.op == 5 then op = " % "
		elseif node.op == 6 then op = " ^ "
		elseif node.op == 7 then op = " .. "
		elseif node.op == 8 then op = " ~= "
		elseif node.op == 9 then op = " == "
		elseif node.op == 10 then op = " < "
		elseif node.op == 11 then op = " <= "
		elseif node.op == 12 then op = " > "
		elseif node.op == 13 then op = " >= "
		elseif node.op == 14 then op = " and "
		elseif node.op == 15 then op = " or "
		end

		return left .. op .. right
	elseif node.kind == "ExprInterpString" then
		local parts = {}
		for i, str in ipairs(node.strings) do
			table.insert(parts, string.format("%q", str))
			if i <= #node.expressions then
				local expr = self:_generateValueCode(node.expressions[i])
				if expr then
					table.insert(parts, "tostring(" .. expr .. ")")
				end
			end
		end
		return "table.concat({" .. table.concat(parts, ", ") .. "})"
	end

	return nil
end

function Parser:_resolveValue(node: any, sandbox: Sandbox, locals: { [string]: any }?): any
	local simple = self:_resolveSimpleValue(node)
	if simple ~= nil then
		return simple
	end

	local safeKinds = {
		"ExprGroup",
		"ExprIndexName",
		"ExprIndexExpr",
		"ExprLocal",
		"ExprGlobal",
		"ExprCall",
		"ExprVarargs",
		"ExprUnary",
		"ExprBinary",
		"ExprTable",
		"ExprInterpString",
	}

	if table.find(safeKinds, node.kind) then
		-- For expressions involving locals, we need to capture them
		local exprCode = self:_generateValueCode(node)
		if exprCode then
			-- Check if this expression uses local variables
			local usesLocals = false
			local localNames = {}

			walkAST(node, function(child)
				if child.kind == "ExprLocal" then
					usesLocals = true
					local name = child["local"] and child["local"].name
					if name then
						localNames[name] = true
					end
				end
			end)

			if usesLocals and locals then
				-- Build a function that captures locals
				local paramParts = {}
				local argParts = {}
				for name in pairs(localNames) do
					table.insert(paramParts, name)
					table.insert(argParts, "locals." .. name)
				end

				local code = string.format(
					"local function _resolve(%s) return %s end",
					table.concat(paramParts, ", "),
					exprCode
				)

				-- Execute to get the function
				local ok, fn = pcall(function()
					return sandbox:ExecuteString(code)
				end)

				if ok and type(fn) == "function" then
					-- Call with the captured locals
					local ok2, result = pcall(function()
						return fn(table.unpack(argParts))
					end)
					if ok2 then
						return result
					end
				end
			else
				-- No locals, just execute directly
				local ok, result = pcall(function()
					return sandbox:ExecuteString("return " .. exprCode)
				end)
				if ok then
					return result
				else
					return "<error: " .. tostring(result) .. ">"
				end
			end
		end
	end

	return nil
end

function Parser:_resolveValueWithLocals(node: any, sandbox: Sandbox, locals: { [string]: any }): any
	local simple = self:_resolveSimpleValue(node)
	if simple ~= nil then
		return simple
	end

	local safeKinds = {
		"ExprGroup",
		"ExprIndexName",
		"ExprIndexExpr",
		"ExprLocal",
		"ExprGlobal",
		"ExprCall",
		"ExprVarargs",
		"ExprUnary",
		"ExprBinary",
		"ExprTable",
		"ExprInterpString",
	}

	if table.find(safeKinds, node.kind) then
		local exprCode = self:_generateValueCode(node)
		if exprCode then
			-- Build a function that captures locals as arguments
			local argNames = {}
			local argValues = {}
			for name, value in pairs(locals) do
				table.insert(argNames, name)
				table.insert(argValues, value)
			end

			local code = string.format(
				"return (function(%s) return %s end)(%s)",
				table.concat(argNames, ", "),
				exprCode,
				table.concat(argValues, ", ")
			)

			local ok, result = pcall(function()
				return sandbox:ExecuteString(code)
			end)

			if ok then
				return result
			else
				return "<error: " .. tostring(result) .. ">"
			end
		end
	end

	return nil
end

-- ??? Public Analysis Methods ??????????????????????????????????????????????????

-- 1. VarParse - Get all variables and their values
function Parser:VarParse(autoResolve: boolean | ((node: any, sandbox: Sandbox) -> any)?, code: string): (boolean, { [string]: Types.VariableInfo }?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local locals: { [string]: Types.VariableInfo } = {}
	local globals: { [string]: Types.VariableInfo } = {}

	-- Determine if we should resolve values
	local shouldResolve = false
	local resolveFn: ((node: any, sandbox: Sandbox, locals: { [string]: any }) -> any)?

	if type(autoResolve) == "function" then
		shouldResolve = true
		resolveFn = autoResolve
	elseif autoResolve == true then
		shouldResolve = true
		resolveFn = function(node, sb, locs)
			return self:_resolveValueWithLocals(node, sb, locs)
		end
	end

	-- First pass: collect all local values if resolving
	local localValues: { [string]: any } = {}

	if shouldResolve then
		walkAST(result.root, function(node)
			if node.kind == "StatLocal" then
				for i, var in ipairs(node.vars) do
					local name = var.name
					if node.values and node.values[i] then
						local value = resolveFn(node.values[i], self._sandbox, localValues)
						if value == nil then
							value = self:_resolveSimpleValue(node.values[i])
						end
						if value == nil then
							value = "<unknown>"
						end
						localValues[name] = value
					end
				end
			end
		end)
	end

	-- Second pass: build the final result
	walkAST(result.root, function(node)
		if node.kind == "StatLocal" then
			for i, var in ipairs(node.vars) do
				local name = var.name
				local value = nil

				if shouldResolve then
					value = localValues[name]
				else
					-- Only resolve simple literals
					if node.values and node.values[i] then
						value = self:_resolveSimpleValue(node.values[i])
					end
				end

				if value == nil then
					value = "<unknown>"
				end

				locals[name] = {
					name = name,
					location = var.location,
					annotation = var.annotation,
					isConst = var.isConst or false,
					value = value,
				}
			end
		elseif node.kind == "ExprGlobal" then
			local name = node.name
			if not globals[name] then
				local value = self._sandbox:GetGlobal(name)
				globals[name] = {
					name = name,
					location = node.location,
					annotation = nil,
					isConst = false,
					value = value,
				}
			end
		end
	end)

	return true, { locals = locals, globals = globals }, nil
end

-- 2. DependencyGraph - Map variable dependencies
function Parser:DependencyGraph(code: string): (boolean, { [string]: Types.DependencyInfo }?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local deps: { [string]: Types.DependencyInfo } = {}

	walkAST(result.root, function(node)
		if node.kind == "StatLocal" then
			for i, var in ipairs(node.vars) do
				local name = var.name
				deps[name] = deps[name] or { dependsOn = {}, usedBy = {} }

				if node.values and node.values[i] then
					local found: { string } = {}
					walkAST(node.values[i], function(child)
						local depName = getVariableName(child)
						if depName and depName ~= name then
							found[depName] = true
						end
					end)

					for dep, _ in pairs(found) do
						table.insert(deps[name].dependsOn, dep)
					end
				end
			end
		end
	end)

	for var, info in pairs(deps) do
		for _, dep in ipairs(info.dependsOn) do
			if deps[dep] then
				table.insert(deps[dep].usedBy, var)
			end
		end
	end

	return true, deps, nil
end

-- 3. FunctionCallTree - Map function call relationships
function Parser:FunctionCallTree(code: string): (boolean, { [string]: Types.FunctionCallInfo }?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local calls: { [string]: Types.FunctionCallInfo } = {}

	walkAST(result.root, function(node)
		if node.kind == "StatFunction" or node.kind == "StatLocalFunction" then
			local funcName = getFunctionName(node)
			calls[funcName] = calls[funcName] or {
				name = funcName,
				location = node.location,
				calls = {},
				calledBy = {},
				isLocal = node.kind == "StatLocalFunction",
			}
		elseif node.kind == "ExprFunction" then
			local funcName = getFunctionName(node)
			calls[funcName] = calls[funcName] or {
				name = funcName,
				location = node.location,
				calls = {},
				calledBy = {},
				isLocal = false,
			}
		end
	end)

	walkAST(result.root, function(node)
		if node.kind == "ExprCall" then
			local called = getCalledFunctionName(node)
			local parent = node._parent
			local callerName: string? = nil
			while parent do
				if parent.kind == "StatFunction" or parent.kind == "StatLocalFunction" or parent.kind == "ExprFunction" then
					callerName = getFunctionName(parent)
					break
				end
				parent = parent._parent
			end

			if callerName then
				local info = calls[callerName]
				if info then
					table.insert(info.calls, called)
					if calls[called] and not table.find(calls[called].calledBy, callerName) then
						table.insert(calls[called].calledBy, callerName)
					end
				end
			end
		end
	end)

	return true, calls, nil
end

-- 4. GlobalUsage - Find all global accesses
function Parser:GlobalUsage(code: string): (boolean, { [string]: { Types.VariableUsage } }?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local usage: { [string]: { Types.VariableUsage } } = {}

	walkAST(result.root, function(node)
		if node.kind == "ExprGlobal" then
			local name = node.name
			usage[name] = usage[name] or {}
			table.insert(usage[name], {
				name = name,
				line = node.location.begin.line + 1,
				column = node.location.begin.column + 1,
			})
		end
	end)

	return true, usage, nil
end

-- 5. SecurityAudit - Find security risks (uses configurable dangerous functions)
function Parser:SecurityAudit(code: string): (boolean, Types.AuditResult?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local audit: Types.AuditResult = {
		risks = {},
		blocked = {},
		allowed = {},
		summary = {
			totalRisks = 0,
			totalBlocked = 0,
			totalAllowed = 0,
			hasCriticalRisks = false,
		}
	}

	walkAST(result.root, function(node)
		if node.kind == "ExprGlobal" then
			local name = node.name
			if self._sandbox:InBlacklist(name) then
				table.insert(audit.blocked, name)
			else
				table.insert(audit.allowed, name)
			end
		end

		if node.kind == "ExprCall" then
			local funcName = getCalledFunctionName(node)

			-- Debug: Print what we found
			-- print("Function call detected:", funcName)

			if self:_isDangerousFunctionName(funcName) then
				table.insert(audit.risks, {
					type = Types.Enums.SecurityRiskType.FunctionCall,
					name = funcName,
					location = node.location,
					severity = Types.Enums.SecuritySeverity.Critical,
					description = string.format("Dangerous function call: %s", funcName),
				})
			end
		end

		if node.kind == "StatLocal" or node.kind == "StatAssign" then
			for _, value in ipairs(node.values or {}) do
				if value.kind == "ExprCall" then
					local funcName = getCalledFunctionName(value)
					if funcName == "require" and self:_isDangerousFunctionName("require") then
						table.insert(audit.risks, {
							type = Types.Enums.SecurityRiskType.Require,
							name = "require",
							location = value.location,
							severity = Types.Enums.SecuritySeverity.Medium,
							description = "Dynamic require usage detected",
						})
					end
				end
			end
		end
	end)

	audit.summary.totalRisks = #audit.risks
	audit.summary.totalBlocked = #audit.blocked
	audit.summary.totalAllowed = #audit.allowed

	for _, risk in ipairs(audit.risks) do
		if risk.severity == Types.Enums.SecuritySeverity.Critical then
			audit.summary.hasCriticalRisks = true
			break
		end
	end

	return true, audit, nil
end

-- 6. CodeComplexity - Measure code complexity
function Parser:CodeComplexity(code: string): (boolean, Types.ComplexityMetrics?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local metrics: Types.ComplexityMetrics = {
		depth = 0,
		branches = 0,
		loops = 0,
		functions = 0,
		recursion = false,
		totalStatements = 0,
		maxNesting = 0,
	}

	walkAST(result.root, function(node, depth)
		metrics.depth = math.max(metrics.depth, depth)
		metrics.maxNesting = math.max(metrics.maxNesting, depth)

		if node.kind == "StatIf" then
			metrics.branches = metrics.branches + 1
		elseif node.kind == "StatWhile" or node.kind == "StatRepeat" or node.kind == "StatFor" or node.kind == "StatForIn" then
			metrics.loops = metrics.loops + 1
		elseif node.kind == "ExprFunction" then
			metrics.functions = metrics.functions + 1
		elseif node.kind == "StatBlock" then
			metrics.totalStatements = metrics.totalStatements + #(node.body or {})
		end
	end)

	return true, metrics, nil
end

-- 7. VariableLifecycle - Track variable lifecycle
function Parser:VariableLifecycle(code: string): (boolean, Types.VariableLifecycle?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local lifecycle: Types.VariableLifecycle = {}

	walkAST(result.root, function(node)
		if node.kind == "StatLocal" then
			for _, var in ipairs(node.vars) do
				local name = var.name
				lifecycle[name] = {
					created = node.location.begin.line + 1,
					modified = {},
					used = {},
					isUnused = true,
				}
			end
		end

		if node.kind == "StatAssign" then
			for _, var in ipairs(node.vars) do
				local name = getVariableName(var)
				if name and lifecycle[name] then
					table.insert(lifecycle[name].modified, node.location.begin.line + 1)
					lifecycle[name].isUnused = false
				end
			end
		elseif node.kind == "StatCompoundAssign" then
			local name = getVariableName(node.var)
			if name and lifecycle[name] then
				table.insert(lifecycle[name].modified, node.location.begin.line + 1)
				lifecycle[name].isUnused = false
			end
		end

		if node.kind == "ExprLocal" then
			local name = node["local"] and node["local"].name
			if name and lifecycle[name] then
				table.insert(lifecycle[name].used, node.location.begin.line + 1)
				lifecycle[name].isUnused = false
			end
		end
	end)

	return true, lifecycle, nil
end

-- 8. RequireTree - Map require dependencies
function Parser:RequireTree(code: string): (boolean, { [string]: Types.RequireInfo }?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local requires: { [string]: Types.RequireInfo } = {}

	walkAST(result.root, function(node)
		if node.kind == "ExprCall" and getCalledFunctionName(node) == "require" then
			local target = "unknown"
			local isAsset = false
			local isString = false

			if #node.args > 0 then
				local arg = node.args[1]
				if arg.kind == "ExprConstantString" then
					target = arg.value
					isString = true
				elseif arg.kind == "ExprConstantNumber" then
					target = tostring(arg.value)
					isAsset = true
				end
			end

			requires[target] = {
				target = target,
				location = node.location,
				isAsset = isAsset,
				isString = isString,
			}
		end
	end)

	return true, requires, nil
end

-- 9. CodeScent - Detect code smells
function Parser:CodeScent(code: string): (boolean, { Types.CodeSmell }?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local smells: { Types.CodeSmell } = {}

	walkAST(result.root, function(node, depth)
		local kind = node.kind
		if depth >= 3 and (kind == "StatIf" or kind == "StatWhile" or kind == "StatRepeat" or kind == "StatFor" or kind == "StatForIn" or kind == "ExprFunction") then
			table.insert(smells, {
				type = Types.Enums.CodeSmellType.DeepNesting,
				location = node.location,
				description = string.format("Deep nesting detected (depth: %d)", depth + 1),
				suggestion = "Consider refactoring with early returns or helper functions",
				severity = Types.Enums.SecuritySeverity.Medium,
			})
		end

		if kind == "ExprFunction" then
			local body = node.body
			if body and #(body.body or {}) > 20 then
				table.insert(smells, {
					type = Types.Enums.CodeSmellType.LongFunction,
					location = node.location,
					description = string.format("Long function detected (%d statements)", #(body.body or {})),
					suggestion = "Consider breaking this function into smaller pieces",
					severity = Types.Enums.SecuritySeverity.Low,
				})
			end
		end

		if node.kind == "StatIf" then
			local complexity = 0
			walkAST(node.condition, function(cond)
				if cond.kind == "ExprBinary" then
					complexity = complexity + 1
				end
			end)

			if complexity > 3 then
				table.insert(smells, {
					type = Types.Enums.CodeSmellType.ComplexCondition,
					location = node.location,
					description = string.format("Complex condition detected (%d operators)", complexity),
					suggestion = "Consider simplifying the condition or using helper functions",
					severity = Types.Enums.SecuritySeverity.Medium,
				})
			end
		end

		if node.kind == "ExprGlobal" then
			table.insert(smells, {
				type = Types.Enums.CodeSmellType.GlobalAccess,
				location = node.location,
				description = string.format("Global access: '%s'", node.name),
				suggestion = "Consider using locals or passing values as parameters",
				severity = Types.Enums.SecuritySeverity.Low,
			})
		end
	end)

	return true, smells, nil
end

-- 10. ImpactAnalysis - Show what modifies a variable and what it affects
function Parser:ImpactAnalysis(code: string, variable: string): (boolean, { modifiedBy: { string }, affects: { string } }?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local modifiedBy: { string } = {}
	local affects: { string } = {}

	local function addUnique(list: { string }, value: string)
		if not table.find(list, value) then
			table.insert(list, value)
		end
	end

	local function recordModifier(node: any, name: string?)
		if name ~= variable then
			return
		end
		local parent = node._parent
		while parent do
			if parent.kind == "ExprFunction" or parent.kind == "StatLocalFunction" or parent.kind == "StatFunction" then
				addUnique(modifiedBy, getFunctionName(parent))
				break
			end
			parent = parent._parent
		end
	end

	walkAST(result.root, function(node)
		if node.kind == "StatAssign" then
			for _, var in ipairs(node.vars) do
				recordModifier(node, getVariableName(var))
			end
		elseif node.kind == "StatCompoundAssign" then
			recordModifier(node, getVariableName(node.var))
		end

		if node.kind == "ExprLocal" then
			local name = getVariableName(node)
			if name == variable then
				local parent = node._parent
				while parent do
					if parent.kind == "StatAssign" then
						for _, var in ipairs(parent.vars) do
							local target = getVariableName(var)
							if target and target ~= variable then
								addUnique(affects, target)
							end
						end
					elseif parent.kind == "StatCompoundAssign" then
						local target = getVariableName(parent.var)
						if target and target ~= variable then
							addUnique(affects, target)
						end
					elseif parent.kind == "ExprCall" then
						addUnique(affects, getCalledFunctionName(parent))
					end
					parent = parent._parent
				end
			end
		end
	end)

	return true, { modifiedBy = modifiedBy, affects = affects }, nil
end

-- 11. TraceExecution - Simulate code execution tracing
function Parser:TraceExecution(code: string, maxSteps: number?): (boolean, { Types.TraceStep }?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	maxSteps = maxSteps or 1000
	local steps: { Types.TraceStep } = {}
	local stepCount = 0

	walkAST(result.root, function(node)
		if stepCount >= maxSteps then
			return true
		end

		local line = node.location.begin.line + 1

		if node.kind == "StatLocal" then
			for _, var in ipairs(node.vars) do
				stepCount = stepCount + 1
				table.insert(steps, {
					line = line,
					action = Types.Enums.TraceAction.Assign,
					variable = var.name,
					value = "<unknown>",
					oldValue = nil,
					args = nil,
					functionName = nil,
				})
			end
		elseif node.kind == "StatAssign" then
			for _, var in ipairs(node.vars) do
				local name = getVariableName(var)
				stepCount = stepCount + 1
				table.insert(steps, {
					line = line,
					action = Types.Enums.TraceAction.Modify,
					variable = name,
					value = "<unknown>",
					oldValue = nil,
					args = nil,
					functionName = nil,
				})
			end
		elseif node.kind == "ExprCall" then
			stepCount = stepCount + 1
			table.insert(steps, {
				line = line,
				action = Types.Enums.TraceAction.Call,
				variable = nil,
				value = nil,
				oldValue = nil,
				args = {},
				functionName = getCalledFunctionName(node),
			})
		elseif node.kind == "StatReturn" then
			stepCount = stepCount + 1
			table.insert(steps, {
				line = line,
				action = Types.Enums.TraceAction.Return,
				variable = nil,
				value = nil,
				oldValue = nil,
				args = nil,
				functionName = nil,
			})
		elseif node.kind == "StatIf" then
			stepCount = stepCount + 1
			table.insert(steps, {
				line = line,
				action = Types.Enums.TraceAction.Branch,
				variable = nil,
				value = nil,
				oldValue = nil,
				args = nil,
				functionName = nil,
			})
		elseif node.kind == "StatCompoundAssign" then
			stepCount = stepCount + 1
			table.insert(steps, {
				line = line,
				action = Types.Enums.TraceAction.Modify,
				variable = getVariableName(node.var),
				value = "<unknown>",
				oldValue = nil,
				args = nil,
				functionName = nil,
			})
		elseif node.kind == "StatWhile" or node.kind == "StatRepeat" or node.kind == "StatFor" or node.kind == "StatForIn" then
			stepCount = stepCount + 1
			table.insert(steps, {
				line = line,
				action = Types.Enums.TraceAction.Loop,
				variable = nil,
				value = nil,
				oldValue = nil,
				args = nil,
				functionName = nil,
			})
		elseif node.kind == "ExprFunction" then
			stepCount = stepCount + 1
			table.insert(steps, {
				line = line,
				action = Types.Enums.TraceAction.Function,
				variable = nil,
				value = nil,
				oldValue = nil,
				args = nil,
				functionName = getFunctionName(node),
			})
		elseif node.kind == "ExprGlobal" then
			stepCount = stepCount + 1
			table.insert(steps, {
				line = line,
				action = Types.Enums.TraceAction.Global,
				variable = node.name,
				value = nil,
				oldValue = nil,
				args = nil,
				functionName = nil,
			})
		end

		if stepCount >= maxSteps then
			return true
		end
	end)

	return true, steps, nil
end

-- 12. ImportAnalysis - Find all imports/requires
function Parser:ImportAnalysis(code: string): (boolean, { [string]: Types.ImportInfo }?, { { location: Types.Location, message: string } }?)
	local ok, result = ParserCore.parse(code)
	if not ok then
		return false, nil, result.errors
	end

	local imports: { [string]: Types.ImportInfo } = {}

	walkAST(result.root, function(node)
		if node.kind == "ExprCall" then
			local funcName = getCalledFunctionName(node)
			if funcName == "require" then
				local target = "unknown"

				if #node.args > 0 then
					local arg = node.args[1]
					if arg.kind == "ExprConstantString" then
						target = arg.value
					elseif arg.kind == "ExprConstantNumber" then
						target = tostring(arg.value)
					end
				end

				imports[target] = {
					source = target,
					location = node.location,
					isRequire = true,
					target = target,
				}
			end
		end
	end)

	return true, imports, nil
end

-- ??? Export ???????????????????????????????????????????????????????????????????

return Parser