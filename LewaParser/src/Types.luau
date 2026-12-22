-- Shared public types for LewaParser. This module returns an empty table; it
-- exists so every module can name the same concrete types.

export type Symbol = { __tostring: () -> string }

export type Position = { line: number, column: number }
export type Location = { begin: Position, end_: Position }

export type CstData = {
	[string]: string | number | boolean | Position | { Position } | nil,
}

export type NodeValue =
	string
	| number
	| boolean
	| Symbol
	| Location
	| Position
	| CstData
	| Node
	| Variable
	| { NodeValue }
	| { Position }
	| { [string]: NodeValue }
	| nil

export type IfBranch = {
	condition: Node,
	block: Node?,
	value: Node?,
}

export type Node = {
	kind: Symbol,
	startIndex: number,
	endIndex: number,
	location: Location,
	name: string?,
	names: { string }?,
	raw: string?,
	message: string?,
	keyword: string?,
	syntaxId: string?,
	op: Symbol?,
	method: string?,
	body: Node?,
	func: Node?,
	callee: Node?,
	object: Node?,
	index: Node?,
	target: Node?,
	left: Node?,
	right: Node?,
	operand: Node?,
	expression: Node?,
	condition: Node?,
	block: Node?,
	thenBlock: Node?,
	elseBlock: Node?,
	thenValue: Node?,
	elseValue: Node?,
	type_: Node?,
	returnType: Node?,
	base: Node?,
	vararg: Node?,
	start: Node?,
	limit: Node?,
	step: Node?,
	value: NodeValue,
	statements: { Node }?,
	values: { Node }?,
	targets: { Node }?,
	args: { Node }?,
	items: { Node }?,
	segments: { Node }?,
	fields: { Node }?,
	parameters: { Node }?,
	paramTypes: { Node }?,
	generics: { Node }?,
	arguments: { Node }?,
	iterators: { Node }?,
	elseIfs: { IfBranch }?,
	variables: { Variable }?,
	variable: Variable?,
	selfVariable: Variable?,
	isWrite: boolean?,
	isRead: boolean?,
	isConst: boolean?,
	assignsConst: boolean?,
	exported: boolean?,
	isVararg: boolean?,
	suffix: boolean?,
	nameRange: { number }?,
	keywordRange: { number }?,
	firstSegmentRange: { number }?,
	nameLocation: Location?,
	cst: CstData?,
	parseResult: string?,
	low: number?,
	high: number?,
	quoteStyle: string?,
	blockDepth: number?,
	functionDepth: number?,
	loopDepth: number?,
	upvalue: boolean?,
	captured: boolean?,
	expressions: { Node }?,
	messageIndex: number?,
	attributeDetails: { AttributeDetail }?,
	[string]: NodeValue,
}

export type AttributeDetail = {
	name: string,
	args: { Node },
	raw: string?,
}

export type ParseFailure = {
	__lewa: boolean?,
	message: string,
	hint: string?,
	token: Token?,
	partial: Node?,
}

export type FunctionParseInfo = {
	displayName: string?,
	isMethod: boolean?,
	attributes: Node?,
	attributeDetails: { AttributeDetail }?,
	statementName: string?,
}

export type Token = {
	kind: number,
	startIndex: number,
	endIndex: number,
	line: number,
	column: number,
	endLine: number,
	endColumn: number,
	value: number | string | nil,
	raw: string,
	parseResult: string?,
	isInteger: boolean?,
	low: number?,
	high: number?,
	quoteStyle: string?,
	blockDepth: number?,
}

export type Comment = {
	text: string,
	raw: string,
	isLong: boolean,
	startIndex: number,
	endIndex: number,
	location: Location,
}

export type HotComment = {
	name: string,
	value: string?,
	location: Location?,
	comment: Comment,
	header: boolean?,
}

export type ErrorRecord = {
	message: string,
	hint: string?,
	location: Location?,
	kind: string?,
}

export type Variable = {
	id: number,
	name: string,
	kind: Symbol,
	reads: number,
	writes: number,
	references: { Node },
	scopeDepth: number,
	location: Location?,
	nameRange: { number }?,
	shadows: Variable?,
	functionDepth: number?,
	loopDepth: number?,
	captured: boolean?,
	declaration: Node?,
	type_: Node?,
	constant: boolean?,
	constWrites: number?,
	exported: boolean?,
	extraNameRanges: { { number } }?,
	implicit: boolean?,
	[string]: string | number | boolean | Symbol | Location | Node | Variable | { Node } | { number } | { { number } } | nil,
}

export type Edit = {
	startIndex: number,
	endIndex: number,
	text: string,
}

export type EnumsTable = {
	BinaryOps: { [string]: Symbol },
	Confidence: { [string]: Symbol },
	Expressions: { [string]: Symbol },
	Issues: { [string]: Symbol },
	Reasons: { [string]: Symbol },
	RequireKinds: { [string]: Symbol },
	Severity: { [string]: Symbol },
	Statements: { [string]: Symbol },
	StringParts: { [string]: Symbol },
	TableItems: { [string]: Symbol },
	TypeFields: { [string]: Symbol },
	TypeParams: { [string]: Symbol },
	Types: { [string]: Symbol },
	UnaryOps: { [string]: Symbol },
	VariableKinds: { [string]: Symbol },
	TypeAnnotationKinds: { [string]: Symbol },
}

export type TokenKindTable = { [string]: number, Names: { string } }

export type GlobalInfo = {
	name: string,
	reads: number,
	writes: number,
	references: { Node },
}

export type RequireInfo = {
	node: Node,
	argument: Node?,
	raw: string,
	path: string?,
	kind: Symbol,
	location: Location?,
	line: number,
	column: number,
	target: string?,
	confidence: Symbol?,
}

export type 	TypeAnnotation = {
	kind: Symbol,
	name: string?,
	type_: Node,
	text: string,
	variable: Variable?,
	owner: Node,
	inferred: boolean,
}

export type ComplexityStats = {
	lines: number,
	bytes: number,
	statements: number,
	functions: number,
	loops: number,
	branches: number,
	maxNesting: number,
	score: number,
}

export type PatternPredicate = (node: Node?) -> boolean

export type PatternSpec = Symbol | PatternPredicate | { Symbol } | { kind: (Symbol | { Symbol })?, where: PatternPredicate? }

export type RuleOptionValue = boolean | string

export type ParseFragment = {
	resumePosition: Position?,
	localStack: { string }?,
}

export type LexerOptions = {
	captureComments: boolean?,
	startPosition: Position?,
	allowInteger: boolean?,
}

export type CallCst = {
	openPosition: Position?,
	closePosition: Position?,
	commaPositions: { Position },
	sugar: string?,
}

export type Options = {
	ignorePattern: string?,
	indent: string?,
	builtin: boolean?,
	passes: number?,
	paths: { [string]: string }?,
	duplicatesMinLength: number?,
	rules: RuleSpec | { RuleSpec } | { [string]: RuleOptionValue }?,
	packs: PackSpec | { PackSpec }?,
	syntax: SyntaxFeatureSpec | { SyntaxFeatureSpec }?,
	recursionLimit: number?,
	errorLimit: number?,
	typeLengthLimit: number?,
	noErrorLimit: boolean?,
	storeCstData: boolean?,
	captureComments: boolean?,
	allowDeclarationSyntax: boolean?,
	integerLiterals: boolean?,
	parseFragment: ParseFragment?,
}

export type EditResult = Edit | { Edit } | nil

export type Issue = {
	kind: Symbol?,
	reason: Symbol?,
	severity: Symbol?,
	confidence: Symbol?,
	message: string,
	title: string?,
	ruleId: string?,
	fileId: string?,
	name: string?,
	location: Location?,
	node: Node?,
	variable: Variable?,
	shadowed: Variable?,
	rule: Rule?,
	edits: EditResult,
	[string]: string | number | boolean | Symbol | Location | Node | Variable | Rule | Edit | { Edit } | { Node } | nil,
}

export type CheckResult = Issue | { Issue } | string | nil

export type FixResult = Edit | { Edit } | nil

export type ParserState = {
	source: string,
	tokens: { Token },
	pos: number,
	prev: Token?,
	errors: { ErrorRecord },
	comments: { Comment },
	options: Options,
	scopes: { [number]: { [string]: Variable } },
	scopeDepth: number,
	variables: { Variable },
	variablesSize: number,
	nextVariableId: number,
	syntax: { SyntaxFeature },
	depth: number,
	recursionLimit: number,
	errorLimit: number,
	typeLengthLimit: number,
	typeCount: number,
	storeCstData: boolean,
	captureComments: boolean,
	integerLiterals: boolean,
	allowDeclarationSyntax: boolean,
	functionDepth: number,
	loopDepth: number,
	hasValueExport: boolean,
	hasModuleReturn: boolean,
	exportedValueNames: { [string]: Token },
	aborted: boolean,
	conditionHooks: { (ParserState, string?) -> ConditionHookResult? },
	statementHooks: { (ParserState) -> Node? },
	prefixHooks: { (ParserState) -> Node? },
	ops: ParserOps,
}

export type ConditionScope = {
	node: Node,
	enterScope: ((owner: ParserState) -> ())?,
	leaveScope: ((owner: ParserState) -> ())?,
}

export type ConditionHookResult = Node | ConditionScope

export type ParserOps = {
	parseExpr: (ParserState, number?) -> Node,
	parseCondition: (ParserState, string?) -> ConditionScope,
	parseUnary: (ParserState) -> Node,
	parsePower: (ParserState) -> Node,
	parseExprList: (ParserState) -> { Node },
	parsePrefix: (ParserState) -> Node,
	parseSuffixes: (ParserState, Node) -> Node,
	parseCallArgs: (ParserState) -> ({ Node }, CallCst?),
	parseTable: (ParserState) -> Node,
	parseIfElse: (ParserState) -> Node,
	parseInterpolatedString: (ParserState) -> Node,
	parseType: (ParserState) -> Node,
	parseGenerics: (ParserState) -> { Node }?,
	parseFunctionRest: (ParserState, Token, FunctionParseInfo?) -> Node?,
	recoverStatement: (ParserState, Token, number, ErrorRecord?) -> Node,
	parseStatement: (ParserState) -> Node,
	parseBlock: (ParserState) -> Node,
	parseBlockNoScope: (ParserState) -> Node,
	parseStatementSafe: (ParserState) -> Node?,
	parseLocal: (ParserState, Node?, { AttributeDetail }?) -> Node,
	parseConst: (ParserState, Node?, { AttributeDetail }?) -> Node,
	parseExportValue: (ParserState, Node?, { AttributeDetail }?) -> Node,
	parseFunctionStatement: (ParserState, Node?, { AttributeDetail }?) -> Node,
	parseAttributes: (ParserState) -> ({ string }, { AttributeDetail }),
	parseDeclare: (ParserState) -> Node,
	parseIfStatement: (ParserState) -> Node,
	parseWhile: (ParserState) -> Node,
	parseRepeat: (ParserState) -> Node,
	parseDo: (ParserState) -> Node,
	parseReturn: (ParserState) -> Node,
	parseFor: (ParserState) -> Node,
	parseTypeDeclaration: (ParserState, boolean?) -> Node,
	looksLikeTypeDeclaration: (ParserState) -> boolean,
	looksLikeExportType: (ParserState) -> boolean,
	parseExprStatement: (ParserState) -> Node,
}

export type ParseResult = {
	source: string,
	root: Node,
	errors: { ErrorRecord },
	comments: { Comment },
	variables: { Variable },
	tokens: { Token },
	tokenCount: number,
	aborted: boolean,
}

export type Visitor = (node: Node, parent: Node?, depth: number) -> ()

export type DocLike = {
	source: string,
	options: Options,
	root: Node,
	variables: { Variable },
	Parent: (self: DocLike, node: Node) -> Node?,
	Text: (self: DocLike, node: Node?) -> string,
	Find: (self: DocLike, kindOrKinds: Symbol | { Symbol }) -> { Node },
	Replace: (self: DocLike, node: Node, text: string) -> Edit,
	Remove: (self: DocLike, node: Node) -> Edit,
	InsertBefore: (self: DocLike, node: Node, text: string) -> Edit,
	InsertAfter: (self: DocLike, node: Node, text: string) -> Edit,
	Apply: (self: DocLike, edits: { Edit }) -> (string?, string?),
	Reparse: (self: DocLike, source: string) -> DocLike,
	Functions: (self: DocLike) -> { Node },
	TypeAnnotations: (self: DocLike, inferTypes: boolean?) -> { TypeAnnotation },
	Complexity: (self: DocLike) -> ComplexityStats,
	Requires: (self: DocLike) -> { RequireInfo },
}

export type ProjectFileLike = {
	id: string,
	source: string,
	doc: DocLike,
	requires: { RequireInfo },
	dependencies: { string },
	dependents: { string },
}

export type RequireEdge = {
	from: string,
	to: string?,
	raw: string,
	path: string?,
	kind: Symbol,
	line: number,
	column: number,
	location: Location?,
	confidence: Symbol,
	node: Node?,
	argument: Node?,
}

export type ProjectLike = {
	Enums: EnumsTable,
	edges: { RequireEdge },
	files: { [string]: ProjectFileLike },
}

export type InferredType = {
	type_: Node,
	text: string,
	exported: boolean?,
}

export type ModuleTypeInfo = {
	fileId: string,
	exportType: InferredType,
	exported: boolean,
	annotations: { TypeAnnotation },
}

export type UnparserOps = {
	expr: (UnparserState, Node?, number?) -> string,
	type: (UnparserState, Node, number?) -> string,
	stmt: (UnparserState, Node, number) -> string,
	block: (UnparserState, Node, number) -> string,
	functionText: (UnparserState, Node, number) -> string,
}

export type UnparserState = {
	indent: string,
	level: number,
	ops: UnparserOps,
}

export type ContextModule = {
	new: (doc: DocLike, resolution: Resolution, options: Options?) -> RuleContext,
}

export type RuleContext = {
	doc: DocLike,
	source: string,
	Enums: EnumsTable,
	resolution: Resolution,
	options: Options,
	Parent: (self: RuleContext, node: Node) -> Node?,
	Text: (self: RuleContext, node: Node?) -> string,
	Find: (self: RuleContext, kindOrKinds: Symbol | { Symbol }) -> { Node },
	IsInside: (self: RuleContext, node: Node, kind: Symbol) -> boolean,
	Children: (self: RuleContext, node: Node) -> { Node },
	Apply: (self: RuleContext, edits: { Edit }) -> (string?, string?),
	Replace: (self: RuleContext, node: Node, text: string) -> Edit,
	Remove: (self: RuleContext, node: Node) -> Edit,
	InsertBefore: (self: RuleContext, node: Node, text: string) -> Edit,
	InsertAfter: (self: RuleContext, node: Node, text: string) -> Edit,
}

export type RuleSpec = {
	id: string,
	title: string?,
	description: string?,
	severity: Symbol?,
	confidence: Symbol?,
	appliesTo: (Symbol | { Symbol } | PatternPredicate)?,
	check: (RuleContext, Node) -> CheckResult,
	fix: ((RuleContext, Issue, Node?) -> FixResult)?,
	__normalizedRule: boolean?,
}

export type Rule = {
	__normalizedRule: boolean?,
	id: string,
	title: string,
	description: string?,
	severity: Symbol,
	confidence: Symbol,
	appliesTo: (Symbol | { Symbol } | PatternPredicate)?,
	kinds: { Symbol }?,
	wildcard: boolean?,
	predicate: PatternPredicate?,
	check: (RuleContext, Node) -> CheckResult,
	fix: ((RuleContext, Issue, Node?) -> FixResult)?,
}

export type SyntaxFeatureSpec = {
	id: string,
	title: string?,
	description: string?,
	parseCondition: ((ParserState, string?) -> ConditionHookResult?)?,
	parseStatement: ((ParserState) -> Node?)?,
	parsePrefix: ((ParserState) -> Node?)?,
	__normalizedFeature: boolean?,
}

export type SyntaxFeature = {
	__normalizedFeature: boolean?,
	id: string,
	title: string,
	description: string?,
	parseCondition: ((ParserState, string?) -> ConditionHookResult?)?,
	parseStatement: ((ParserState) -> Node?)?,
	parsePrefix: ((ParserState) -> Node?)?,
}

export type PackSpec = {
	id: string,
	title: string?,
	description: string?,
	rules: RuleSpec | { RuleSpec }?,
	syntax: SyntaxFeatureSpec | { SyntaxFeatureSpec }?,
	__normalizedPack: boolean?,
}

export type Pack = {
	__normalizedPack: boolean?,
	id: string,
	title: string,
	description: string?,
	rules: { Rule },
	syntax: { SyntaxFeature },
}

export type Resolution = {
	packs: { Pack },
	rules: { Rule },
	syntax: { SyntaxFeature },
}

export type FileInput = {
	id: string?,
	source: string,
}

export type FileStats = {
	id: string?,
	lines: number,
	bytes: number,
	statements: number,
	functions: number,
	loops: number,
	branches: number,
	maxNesting: number,
	score: number?,
}

export type ProjectStats = {
	files: { FileStats },
	total: FileStats,
}

export type DuplicateLocation = {
	fileId: string,
	location: Location?,
	node: Node,
}

export type DuplicateGroup = {
	issue: Symbol,
	kind: Symbol,
	severity: Symbol,
	text: string,
	locations: { DuplicateLocation },
	files: { [string]: boolean },
	message: string,
}

return table.freeze({})
