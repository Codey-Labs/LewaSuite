-- Conditional bindings syntax feature:
--   if local x = expr then ... end
--   if const x = expr then ... end
--   elseif local x = expr then ... end
--   while local x = expr do ... end
--   while const x = expr do ... end
--   if local x = expr then a else b (if expression)
-- `const` is a contextual keyword, so `if const then` and `while const do`
-- still parse as ordinary expressions that read a variable named `const`.
local Types = require(script.Parent.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Parent.Enums)
local Factory = require(script.Parent.Parent.Parent.Parser.Factory)
local Cursor = require(script.Parent.Parent.Parent.Parser.Cursor)
local Scopes = require(script.Parent.Parent.Parent.Parser.Scopes)

local SYNTAX_ID = "luau.conditional-bindings.syntax"

local function parseCondition(p: Types.ParserState, _mode: string?): Types.ConditionHookResult?
	local tok = Cursor.cur(p)
	local isConst: boolean
	if tok.kind == T.Local then
		isConst = false
	elseif tok.kind == T.Name and tok.value == "const" then
		local nextTok = Cursor.lookahead(p, 1)
		if not nextTok or nextTok.kind ~= T.Name then
			return nil
		end
		isConst = true
	else
		return nil
	end

	local keywordTok = Cursor.advance(p)
	local nameTok = Cursor.expect(
		p,
		T.Name,
		if isConst then "variable name after 'const'" else "variable name after 'local'"
	)

	local typeNode = nil
	if Cursor.eat(p, T.Colon) then
		typeNode = p.ops.parseType(p)
	end

	Cursor.expect(p, T.Eq, if isConst then "'=' in 'const' binding" else "'=' in 'local' binding")
	if not Cursor.canStartExpression(Cursor.cur(p).kind, p) then
		Factory.fail(p, "expected expression after '=' in conditional binding", Cursor.cur(p))
	end
	-- The initializer is parsed before the binding is declared, so a name in
	-- the initializer still refers to an enclosing variable of the same name.
	local value = p.ops.parseExpr(p, 0)

	local nameLocation = Factory.tokenLocation(nameTok)
	local node = Factory.node(p, E.Expressions.ConditionalBinding, keywordTok, {
		name = nameTok.value :: string,
		isConst = isConst,
		keyword = if isConst then "const" else "local",
		type_ = typeNode,
		value = value,
		nameRange = { nameTok.startIndex, nameTok.endIndex },
		keywordRange = { keywordTok.startIndex, keywordTok.endIndex },
		nameLocation = nameLocation,
		variable = nil,
		syntaxId = SYNTAX_ID,
	})

	local function enterScope(owner: Types.ParserState): ()
		Scopes.push(owner)
		local variable = Scopes.declare(owner, node.name :: string, if node.isConst then E.VariableKinds.Const else E.VariableKinds.Local, {
			nameRange = node.nameRange,
			location = nameLocation,
			declaration = node,
			type_ = node.type_,
			constant = node.isConst,
		})
		node.variable = variable
	end

	local function leaveScope(owner: Types.ParserState): ()
		Scopes.pop(owner)
	end

	return {
		node = node,
		enterScope = enterScope,
		leaveScope = leaveScope,
	}
end

local feature: Types.SyntaxFeatureSpec = {
	id = SYNTAX_ID,
	title = "Conditional bindings syntax",
	description = "Parses `if local`, `if const`, `elseif local`, `while local`, `while const`, and `if local` expressions.",
	parseCondition = parseCondition,
}

local function targetsOf(node: Types.Node): { Types.Node }
	if node.kind == E.Statements.Assign then
		return node.targets :: { Types.Node }
	elseif node.kind == E.Statements.CompoundAssign then
		return { node.target :: Types.Node }
	end
	return {}
end

local constRule: Types.RuleSpec = {
	id = "luau.conditional-bindings.const-assignment",
	title = "Const binding reassigned",
	description = "Reports assignments to a `const` binding.",
	severity = E.Severity.Error,
	confidence = E.Confidence.Exact,
	appliesTo = { E.Statements.Assign, E.Statements.CompoundAssign, E.Statements.Function },
	check = function(_ctx: Types.RuleContext, node: Types.Node): Types.CheckResult
		local issues: { Types.Issue } = {}
		if node.kind == E.Statements.Function then
			local variable = node.variable :: Types.Variable?
			if variable ~= nil and variable.constant then
				issues[#issues + 1] = {
					kind = E.Issues.ConstAssignment,
					reason = E.Reasons.Reassigned,
					name = variable.name,
					variable = variable,
					node = node,
					location = node.location,
					message = `cannot assign to const binding '{variable.name}'`,
				}
			end
			return issues
		end
		for _, target in ipairs(targetsOf(node)) do
			local variable = target.variable :: Types.Variable?
			if target.kind == E.Expressions.Local and variable and variable.constant then
				issues[#issues + 1] = {
					kind = E.Issues.ConstAssignment,
					reason = E.Reasons.Reassigned,
					name = variable.name,
					variable = variable,
					node = target,
					location = target.location,
					message = `cannot assign to const binding '{variable.name}'`,
				}
			end
		end
		return issues
	end,
}

local pack: Types.PackSpec = {
	id = "luau.conditional-bindings",
	title = "Luau conditional bindings",
	description = "Adds `if local`, `if const`, `elseif local`, `while local`, `while const`, and `if local` expression syntax.",
	syntax = { feature },
	rules = { constRule },
}

return pack
