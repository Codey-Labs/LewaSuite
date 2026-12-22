-- Expression suffixes: field access, indexing, calls, and method calls.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Cst = require(script.Parent.Cst)
local Expressions = require(script.Parent.Expressions)

local Calls = {}

local callSugar: { [number]: boolean } = {
	[T.String] = true,
	[T.InterpSimple] = true,
	[T.InterpBegin] = true,
	[T.LBrace] = true,
	[T.LParen] = true,
}

local function isCallSugar(kind: number): boolean
	return callSugar[kind] == true
end

Calls.isCallSugar = isCallSugar

function Calls.parseCallArgs(p: Types.ParserState): ({ Types.Node }, Types.CallCst?)
	local tok = p.tokens[p.pos]
	local args = {}
	local storeCst = p.storeCstData

	if tok.kind == T.String then
		p.prev = tok
		p.pos += 1
		local node = Factory.node(p, E.Expressions.String, tok, {
			value = tok.value,
			raw = tok.raw,
			quoteStyle = tok.quoteStyle,
			blockDepth = tok.blockDepth,
		})
		if storeCst then
			Cst.setString(p, node, "sourceString", tok.raw)
			Cst.setString(p, node, "quoteStyle", tok.quoteStyle)
		end
		args[1] = node
		if storeCst then
			return args, { commaPositions = {}, sugar = "string" }
		end
		return args, nil
	elseif tok.kind == T.InterpSimple then
		p.prev = tok
		p.pos += 1
		local segment = {
			kind = E.StringParts.Text,
			value = tok.value,
			raw = tok.raw,
			location = Factory.tokenLocation(tok),
			startIndex = tok.startIndex,
			endIndex = tok.endIndex,
		}
		args[1] = Factory.node(p, E.Expressions.InterpolatedString, tok, { segments = { segment } })
		if storeCst then
			return args, { commaPositions = {}, sugar = "interpolated" }
		end
		return args, nil
	elseif tok.kind == T.InterpBegin then
		args[1] = p.ops.parseInterpolatedString(p)
		if storeCst then
			return args, { commaPositions = {}, sugar = "interpolated" }
		end
		return args, nil
	elseif tok.kind == T.LBrace then
		args[1] = p.ops.parseTable(p)
		if storeCst then
			return args, { commaPositions = {}, sugar = "table" }
		end
		return args, nil
	end

	local openTok = Cursor.expect(p, T.LParen, "'(' to start function arguments")
	local commas: { Types.Position }? = nil
	if not Cursor.at(p, T.RParen) then
		args[1] = Expressions.parseExprOrError(p)
		while p.tokens[p.pos].kind == T.Comma do
			local commaTok = p.tokens[p.pos]
			p.prev = commaTok
			p.pos += 1
			if storeCst then
				local list = commas
				if not list then
					list = {}
					commas = list
				end
				list[#list + 1] = Cst.position(commaTok)
			end
			args[#args + 1] = Expressions.parseExprOrError(p)
		end
	end
	local closeTok = Cursor.expect(p, T.RParen, "')' to close function arguments")
	if not storeCst then
		return args, nil
	end
	return args, {
		openPosition = Cst.position(openTok),
		closePosition = Cst.position(closeTok),
		commaPositions = commas or {},
		sugar = nil,
	}
end

local function applyCallCst(p: Types.ParserState, node: Types.Node, info: Types.CallCst?): ()
	if not p.storeCstData or not info then
		return
	end
	local cst = node.cst or {}
	node.cst = cst
	if info.openPosition then
		cst.openPosition = info.openPosition
		cst.closePosition = info.closePosition
	end
	if #info.commaPositions > 0 then
		cst.commaPositions = info.commaPositions
	end
	if info.sugar then
		cst.sugar = info.sugar
	end
end

function Calls.parseSuffixes(p: Types.ParserState, expr: Types.Node): Types.Node
	local storeCst = p.storeCstData
	while true do
		local tok = p.tokens[p.pos]
		local k = tok.kind
		if k == T.Dot then
			local dotTok = tok
			p.prev = tok
			p.pos += 1
			local nameTok = Cursor.expect(p, T.Name, "field name after '.'")
			expr = Factory.wrap(p, E.Expressions.Field, expr, {
				object = expr,
				name = nameTok.value,
			})
			if storeCst then
				Cst.setPosition(p, expr, "dotPosition", dotTok)
			end
		elseif k == T.LBracket then
			local openTok = tok
			p.prev = tok
			p.pos += 1
			local index = p.ops.parseExpr(p, 0)
			local closeTok = Cursor.expect(p, T.RBracket, "']' to close index")
			expr = Factory.wrap(p, E.Expressions.Index, expr, {
				object = expr,
				index = index,
			})
			if storeCst then
				Cst.setPosition(p, expr, "openPosition", openTok)
				Cst.setPosition(p, expr, "closePosition", closeTok)
			end
		elseif k == T.Colon then
			local colonTok = tok
			p.prev = tok
			p.pos += 1
			local nameTok = Cursor.expect(p, T.Name, "method name after ':'")
			if not callSugar[p.tokens[p.pos].kind] then
				Factory.fail(p, `expected arguments after method name '{nameTok.value}'`, p.tokens[p.pos])
			end
			local args, info = Calls.parseCallArgs(p)
			expr = Factory.wrap(p, E.Expressions.Call, expr, {
				callee = expr,
				method = nameTok.value,
				args = args,
			})
			if storeCst then
				Cst.setPosition(p, expr, "colonPosition", colonTok)
				applyCallCst(p, expr, info)
			end
		elseif callSugar[k] then
			local args, info = Calls.parseCallArgs(p)
			expr = Factory.wrap(p, E.Expressions.Call, expr, {
				callee = expr,
				method = nil,
				args = args,
			})
			if storeCst then
				applyCallCst(p, expr, info)
			end
		else
			break
		end
	end
	return expr
end

return Calls
