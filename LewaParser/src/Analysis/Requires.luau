-- Finds require calls and turns static arguments into normalized paths.
--   require(script.Parent.Util)            -> path "script.Parent.Util"
--   require(game.ReplicatedStorage.Config) -> path "game.ReplicatedStorage.Config"
--   require(script:WaitForChild("Util"))   -> path "script.Util"
--   require("./Util")                      -> path "./Util"
--   require(name)                          -> kind Computed, path nil
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Walk = require(script.Parent.Parent.Doc.Walk)
local Text = require(script.Parent.Parent.Doc.Text)

local Requires = {}

local function trim(s: string): string
	return (string.match(s, "^%s*(.-)%s*$"))
end

-- Returns segment list for static chains, or nil.
local function chainSegments(node: Types.Node): { string }?
	local kind = node.kind
	if kind == E.Expressions.Parentheses then
		return chainSegments(node.expression :: Types.Node)
	elseif kind == E.Expressions.Global then
		return { node.name :: string }
	elseif kind == E.Expressions.Field then
		local parts = chainSegments(node.object :: Types.Node)
		if not parts then
			return nil
		end
		parts[#parts + 1] = node.name :: string
		return parts
	elseif kind == E.Expressions.Index then
		local parts = chainSegments(node.object :: Types.Node)
		local index = node.index :: Types.Node
		if not parts or index.kind ~= E.Expressions.String then
			return nil
		end
		parts[#parts + 1] = index.value :: string
		return parts
	elseif kind == E.Expressions.Call then
		local args = node.args :: { Types.Node }
		if (node.method == "WaitForChild" or node.method == "FindFirstChild") and #args == 1 and args[1].kind == E.Expressions.String then
			local parts = chainSegments(node.callee :: Types.Node)
			if not parts then
				return nil
			end
			parts[#parts + 1] = args[1].value :: string
			return parts
		end
	end
	return nil
end

local function classifyRoot(rootName: string): Types.Symbol
	if rootName == "script" then
		return E.RequireKinds.Script
	elseif rootName == "game" then
		return E.RequireKinds.Game
	end
	return E.RequireKinds.Path
end

local function startsWith(value: string, prefix: string): boolean
	return value == prefix or string.sub(value, 1, #prefix + 1) == prefix .. "."
end

-- Analyzes one require argument expression.
function Requires.analyzeArgument(arg: Types.Node, source: string): { raw: string, path: string?, kind: Types.Symbol }
	if arg.kind == E.Expressions.String then
		local value = arg.value :: string
		local kind: Types.Symbol
		if startsWith(value, "script") then
			kind = E.RequireKinds.Script
		elseif startsWith(value, "game") then
			kind = E.RequireKinds.Game
		else
			kind = E.RequireKinds.String
		end
		return {
			raw = Text.get(source, arg),
			path = value,
			kind = kind,
		}
	end
	local parts = chainSegments(arg)
	if parts and #parts > 0 then
		local root = parts[1]
		-- A bare global name is a dynamic value (for example require(module)),
		-- not a static instance path. Static paths have at least one field.
		if #parts == 1 and root ~= "script" and root ~= "game" then
			return {
				raw = trim(Text.get(source, arg)),
				path = nil,
				kind = E.RequireKinds.Computed,
			}
		end
		local path = table.concat(parts, ".")
		return {
			raw = Text.get(source, arg),
			path = path,
			kind = classifyRoot(root),
		}
	end
	return {
		raw = trim(Text.get(source, arg)),
		path = nil,
		kind = E.RequireKinds.Computed,
	}
end

function Requires.list(doc: Types.DocLike): { Types.RequireInfo }
	local results: { Types.RequireInfo } = {}
	Walk.walk(doc.root, function(node: Types.Node)
		if node.kind == E.Expressions.Call
			and node.method == nil
			and node.callee.kind == E.Expressions.Global
			and node.callee.name == "require"
			and #node.args >= 1
		then
			local info = Requires.analyzeArgument(node.args[1], doc.source)
			results[#results + 1] = {
				node = node,
				argument = node.args[1],
				raw = info.raw,
				path = info.path,
				kind = info.kind,
				location = node.location,
				line = node.location.begin.line,
				column = node.location.begin.column,
			}
		end
	end)
	return results
end

return Requires
