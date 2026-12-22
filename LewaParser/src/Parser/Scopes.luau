-- Local variable scopes. A variable record tracks reads, writes, and references
-- so unused-variable analysis and rename do not need a second tree pass.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)

local Scopes = {}

function Scopes.push(p: Types.ParserState): ()
	p.scopeDepth += 1
	p.scopes[p.scopeDepth] = {}
end

function Scopes.pop(p: Types.ParserState): ()
	p.scopes[p.scopeDepth] = nil
	p.scopeDepth -= 1
end

function Scopes.resolve(p: Types.ParserState, name: string): Types.Variable?
	for depth = p.scopeDepth, 0, -1 do
		local scope = p.scopes[depth]
		if scope then
			local variable = scope[name]
			if variable then
				return variable
			end
		end
	end
	return nil
end

local function declareBase(p: Types.ParserState, name: string, kind: Types.Symbol): Types.Variable
	local variable: Types.Variable = {
		id = p.nextVariableId,
		name = name,
		kind = kind,
		reads = 0,
		writes = 0,
		references = {},
		scopeDepth = p.scopeDepth,
		functionDepth = p.functionDepth,
		loopDepth = p.loopDepth,
		captured = false,
	}
	p.nextVariableId += 1
	-- Shadowing check: look in enclosing scopes before this name is inserted.
	variable.shadows = Scopes.resolve(p, name)
	if not p.scopes[p.scopeDepth] then
		p.scopes[p.scopeDepth] = {}
	end
	p.scopes[p.scopeDepth][name] = variable
	p.variables[p.variablesSize + 1] = variable
	p.variablesSize += 1
	return variable
end

function Scopes.declare(p: Types.ParserState, name: string, kind: Types.Symbol, meta: { [string]: Types.NodeValue }?): Types.Variable
	local variable = declareBase(p, name, kind)
	if meta then
		variable.nameRange = meta.nameRange :: { number }?
		variable.location = meta.location :: Types.Location?
		variable.declaration = meta.declaration :: Types.Node?
		variable.type_ = meta.type_ :: Types.Node?
		variable.implicit = meta.implicit :: boolean?
		variable.constant = meta.constant :: boolean?
	end
	return variable
end

-- Fast declaration for token-backed locals: builds metadata directly from the
-- name token without a temporary meta table.
function Scopes.declareToken(
	p: Types.ParserState,
	name: string,
	kind: Types.Symbol,
	tok: Types.Token,
	typeNode: Types.Node?
): Types.Variable
	local variable = declareBase(p, name, kind)
	variable.nameRange = { tok.startIndex, tok.endIndex }
	variable.location = {
		begin = { line = tok.line, column = tok.column },
		end_ = { line = tok.endLine, column = tok.endColumn },
	}
	if typeNode ~= nil then
		variable.type_ = typeNode
	end
	return variable
end

-- Marks a resolved local expression as an assignment target.
function Scopes.markWrite(node: Types.Node, isCompound: boolean): ()
	local variable = node.variable :: Types.Variable?
	if not variable then
		node.isWrite = true
		return
	end
	if variable.constant then
		variable.constWrites = (variable.constWrites or 0) + 1
		node.assignsConst = true
	end
	if isCompound then
		-- Compound assignment reads and writes.
		variable.writes += 1
	else
		-- Prefix parsing counted a read; undo it and count a write.
		variable.reads -= 1
		variable.writes += 1
	end
	node.isWrite = true
end

return Scopes
