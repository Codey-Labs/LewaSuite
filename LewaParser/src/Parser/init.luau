--!native
--!optimize 2
-- Parser entry point: pairs the lexer with the statement and expression modules
-- and creates the state object shared by all parser modules.
local Shared = require(script.Parent.Types)
local Enums = require(script.Parent.Enums)
local Factory = require(script.Factory)
local Lexer = require(script.Parent.Lexer)
local Rules = require(script.Parent.Rules)
local Scopes = require(script.Scopes)
local Expressions = require(script.Expressions)
local ExpressionPrefix = require(script.ExpressionPrefix)
local Calls = require(script.Calls)
local Tables = require(script.Tables)
local IfExpression = require(script.IfExpression)
local InterpolatedStringExpr = require(script.InterpolatedStringExpr)
local Types = require(script.Types)
local Generics = require(script.Generics)
local FunctionBody = require(script.FunctionBody)
local Statements = require(script.Statements)
local ErrorRecovery = require(script.ErrorRecovery)
local Declarations = require(script.Declarations)
local Assignments = require(script.Assignments)
local ControlFlow = require(script.ControlFlow)
local Loops = require(script.Loops)
local TypeDeclarations = require(script.TypeDeclarations)
local Attributes = require(script.Attributes)

local Parser = {}

local tokenize = Lexer.tokenize
local syntaxFor = Rules.syntaxFor

local function collectHooks(syntax: { Shared.SyntaxFeature })
	local conditionHooks: { (Shared.ParserState, string?) -> Shared.ConditionHookResult? } = {}
	local statementHooks: { (Shared.ParserState) -> Shared.Node? } = {}
	local prefixHooks: { (Shared.ParserState) -> Shared.Node? } = {}
	for i = 1, #syntax do
		local feature = syntax[i]
		if feature.parseCondition then
			conditionHooks[#conditionHooks + 1] = feature.parseCondition
		end
		if feature.parseStatement then
			statementHooks[#statementHooks + 1] = feature.parseStatement
		end
		if feature.parsePrefix then
			prefixHooks[#prefixHooks + 1] = feature.parsePrefix
		end
	end
	return conditionHooks, statementHooks, prefixHooks
end

local defaultSyntax = syntaxFor(nil)
local defaultConditionHooks, defaultStatementHooks, defaultPrefixHooks = collectHooks(defaultSyntax)

local parserModules = {
	Declarations = Declarations,
	Assignments = Assignments,
	ControlFlow = ControlFlow,
	Loops = Loops,
	TypeDeclarations = TypeDeclarations,
	Attributes = Attributes,
}

-- Parses an if/elseif/while condition. Syntax features can return a
-- scoped binding wrapper; the default is a plain expression.
local function parseCondition(owner: Shared.ParserState, mode: string?): Shared.ConditionScope
	local hooks = owner.conditionHooks
	for i = 1, #hooks do
		local result = hooks[i](owner, mode)
		if result then
			if (result :: Shared.Node).kind ~= nil and (result :: Shared.ConditionScope).node == nil then
				return { node = result :: Shared.Node }
			end
			return result :: Shared.ConditionScope
		end
	end
	return { node = Expressions.parseExpr(owner, 0) }
end

-- Returns the raw parse result: root block, errors, comments, and variables.
function Parser.parse(source: string, options: Shared.Options?): Shared.ParseResult
	options = options or {}
	local recursionLimit = options.recursionLimit or 1000
	local errorLimit = if options.noErrorLimit then 1000000 else (options.errorLimit or 100)
	local typeLengthLimit = options.typeLengthLimit or 1000
	local storeCstData = options.storeCstData == true
	local captureComments = options.captureComments ~= false
	local integerLiterals = options.integerLiterals == true
	local allowDeclarationSyntax = options.allowDeclarationSyntax == true
	local fragment = options.parseFragment
	local startPosition = if fragment then fragment.resumePosition else nil

	local tokens, comments, lexErrors = tokenize(source, {
		captureComments = captureComments,
		startPosition = startPosition,
		allowInteger = integerLiterals,
	})

	-- Syntax features come from the active rule packs (built-in by default).
	local syntax = syntaxFor(options)
	local conditionHooks: { (Shared.ParserState, string?) -> Shared.ConditionHookResult? }
	local statementHooks: { (Shared.ParserState) -> Shared.Node? }
	local prefixHooks: { (Shared.ParserState) -> Shared.Node? }
	if syntax == defaultSyntax then
		conditionHooks, statementHooks, prefixHooks = defaultConditionHooks, defaultStatementHooks, defaultPrefixHooks
	else
		conditionHooks, statementHooks, prefixHooks = collectHooks(syntax)
	end

	local p: Shared.ParserState = {
		source = source,
		tokens = tokens,
		pos = 1,
		prev = nil,
		errors = {},
		comments = comments,
		options = options,
		scopes = { [0] = {} },
		scopeDepth = 0,
		variables = {},
		variablesSize = 0,
		nextVariableId = 0,
		ops = {},
		syntax = syntax,
		depth = 0,
		recursionLimit = recursionLimit,
		errorLimit = errorLimit,
		typeLengthLimit = typeLengthLimit,
		typeCount = 0,
		storeCstData = storeCstData,
		captureComments = captureComments,
		integerLiterals = integerLiterals,
		allowDeclarationSyntax = allowDeclarationSyntax,
		functionDepth = 0,
		loopDepth = 0,
		hasValueExport = false,
		hasModuleReturn = false,
		exportedValueNames = {},
		aborted = false,
		conditionHooks = conditionHooks,
		statementHooks = statementHooks,
		prefixHooks = prefixHooks,
	}

	local errorCount = 0
	for i = 1, #lexErrors do
		if errorCount >= errorLimit then
			p.aborted = true
			break
		end
		errorCount += 1
		p.errors[errorCount] = lexErrors[i]
		if errorCount >= errorLimit then
			p.aborted = true
		end
	end

	-- Fragment parsing: names visible from the enclosing scope.
	if fragment and fragment.localStack then
		local fragmentLocals = fragment.localStack
		for i = 1, #fragmentLocals do
			Scopes.declare(p, fragmentLocals[i], Enums.VariableKinds.Local, {
				implicit = true,
				nameRange = { 0, -1 },
			})
		end
	end

	local ops = p.ops
	ops.parseExpr = Expressions.parseExpr
	ops.parseCondition = parseCondition
	ops.parseUnary = Expressions.parseUnary
	ops.parsePower = Expressions.parsePower
	ops.parseExprList = Expressions.parseExprList
	ops.parsePrefix = ExpressionPrefix.parsePrefix
	ops.parseSuffixes = Calls.parseSuffixes
	ops.parseCallArgs = Calls.parseCallArgs
	ops.parseTable = Tables.parseTable
	ops.parseIfElse = IfExpression.parse
	ops.parseInterpolatedString = InterpolatedStringExpr.parse
	ops.parseType = Types.parse
	ops.parseGenerics = Generics.parse
	ops.parseFunctionRest = FunctionBody.parseRest
	ops.recoverStatement = ErrorRecovery.recover
	Statements.attach(p, parserModules)
	ops.parseDeclare = TypeDeclarations.parseDeclare
	ops.parseConst = Declarations.parseConst

	local root: Shared.Node
	if p.aborted then
		root = {
			kind = Enums.Statements.Block,
			statements = {},
			startIndex = 1,
			endIndex = 0,
			location = { begin = { line = 0, column = 0 }, end_ = { line = 0, column = 0 } },
		}
	else
		local ok, result = pcall(Statements.parseBlock, p)
		if ok then
			root = result
		else
			-- Root-level failure (for example a recursion limit error).
			p.depth = 0
			local message = if type(result) == "table" and result.__lewa then result.message else tostring(result)
			local firstTok = tokens[1]
			Factory.recordError(p, message, if type(result) == "table" and result.token then result.token else firstTok)
			local lastTok = tokens[#tokens]
			root = {
				kind = Enums.Statements.Block,
				statements = {
					{
						kind = Enums.Statements.Error,
						message = message,
						startIndex = firstTok.startIndex,
						endIndex = if lastTok and lastTok.kind ~= 0 then lastTok.endIndex else firstTok.startIndex - 1,
						location = {
							begin = { line = firstTok.line, column = firstTok.column },
							end_ = if lastTok and lastTok.kind ~= 0
									then { line = lastTok.endLine, column = lastTok.endColumn }
									else { line = firstTok.line, column = firstTok.column },
						},
					},
				},
				startIndex = firstTok.startIndex,
				endIndex = if lastTok and lastTok.kind ~= 0 then lastTok.endIndex else firstTok.startIndex - 1,
				location = {
					begin = { line = firstTok.line, column = firstTok.column },
					end_ = if lastTok and lastTok.kind ~= 0
							then { line = lastTok.endLine, column = lastTok.endColumn }
							else { line = firstTok.line, column = firstTok.column },
				},
			}
		end
	end

	return {
		source = source,
		root = root,
		errors = p.errors,
		comments = comments,
		variables = p.variables,
		tokens = tokens,
		tokenCount = #tokens,
		aborted = p.aborted,
	}
end

return Parser
