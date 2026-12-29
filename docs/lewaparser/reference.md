---
description: "Reference for LewaParser enums, parse options, shared types, and the full method index."
---

# Reference

This page lists the public LewaParser enums, option fields, shared types, and method index.

## Module exports

```lua
local LewaParser = require(ReplicatedStorage.LewaParser)

LewaParser.Version -- "1.0.0"
LewaParser.Enums
LewaParser.Edits
LewaParser.Rules
LewaParser.Project
LewaParser.Parse(source, options?) -- Doc
LewaParser.new(options?) -- Parser
LewaParser.Unparse(node?, indentString?) -- string
```

A Parser object from `new` has:

| Member | Description |
| --- | --- |
| `options` | Default options table. |
| `:Parse(source, options?)` | Parse a source string. Per-call options override defaults. |
| `:Unparse(node, indentString?)` | Unparse a node. Uses parser indent when `indentString` is nil. |

## Enums

Enum values are opaque symbols. Compare them with `==`. `tostring(value)` returns a readable label such as `Symbol("Statements.Local")`.

### Statements

`Block`, `Local`, `Assign`, `CompoundAssign`, `Function`, `LocalFunction`, `If`, `For`, `ForIn`, `While`, `Repeat`, `Do`, `Return`, `Break`, `Continue`, `ExprStatement`, `TypeAlias`, `TypeFunction`, `Declare`, `Error`.

### Expressions

`Number`, `Integer`, `String`, `Bool`, `Nil`, `InterpolatedString`, `Local`, `Global`, `Call`, `Function`, `Table`, `Binary`, `Unary`, `Parentheses`, `IfElse`, `ConditionalBinding`, `TypeCast`, `Field`, `Index`, `Varargs`, `Error`.

### Types

`Name`, `Generic`, `Table`, `Function`, `Union`, `Intersection`, `Optional`, `Variadic`, `Tuple`, `Typeof`, `StringLiteral`, `BoolLiteral`, `Parentheses`, `Error`.

### TableItems

`Value`, `NameKey`, `Key`.

### TypeFields

`Property`, `Key`, `Value`.

### TypeParams

`Parameter`, `Type`, `Pack`, `Variadic`.

### StringParts

`Text`, `Expression`.

### BinaryOps

`Add`, `Sub`, `Mul`, `Div`, `IntDiv`, `Mod`, `Pow`, `Concat`, `Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`, `And`, `Or`.

### UnaryOps

`Negate`, `Not`, `Length`.

### Issues

`UnusedVariable`, `UnusedParameter`, `UnusedFunction`, `UnusedRequiredModule`, `ShadowedName`, `UnreachableCode`, `DuplicateFunction`, `ConstAssignment`, `ParseError`.

### Reasons

`NeverRead`, `AssignedButNotUsed`, `Reassigned`.

### RequireKinds

`Script`, `Game`, `String`, `Path`, `Computed`.

### Confidence

`Exact`, `Unknown`.

### Severity

`Info`, `Warning`, `Error`.

### VariableKinds

`Local`, `Const`, `Parameter`, `LocalFunction`, `LoopVariable`, `Self`.

### TypeAnnotationKinds

`Local`, `Parameter`, `LoopVariable`, `Return`, `Vararg`, `Cast`, `ConditionalBinding`, `TypeAlias`, `Declare`, `Const`, `Expression`.

## Options

`Types.Options` is the options record for `Parse`, `LewaParser.new`, `Project.new`, and `Doc:Reparse`.

```lua
{
	ignorePattern = string?,
	indent = string?,
	builtin = boolean?,
	passes = number?,
	paths = { [string]: string }?,
	duplicatesMinLength = number?,
	rules = RuleSpec | { RuleSpec } | { [string]: boolean | string }?,
	packs = PackSpec | { PackSpec }?,
	syntax = SyntaxFeatureSpec | { SyntaxFeatureSpec }?,
	recursionLimit = number?,
	errorLimit = number?,
	typeLengthLimit = number?,
	noErrorLimit = boolean?,
	storeCstData = boolean?,
	captureComments = boolean?,
	allowDeclarationSyntax = boolean?,
	integerLiterals = boolean?,
	parseFragment = ParseFragment?,
}
```

See [Documents](./documents.md#parse-options) for descriptions and defaults.

## Shared types

The shared types are in the `Types` module. If you install LewaParser in `ReplicatedStorage`, the path is `ReplicatedStorage.LewaParser.Types`. That module exists for type names and returns an empty runtime table.

### Position and Location

```lua
Position = { line = number, column = number } -- 0-based
Location = { begin = Position, end_ = Position }
```

### Node

A node has `kind`, `startIndex`, `endIndex`, `location`, and optional kind-specific fields. See [Nodes](./nodes.md).

Common optional fields include:

`name`, `names`, `raw`, `message`, `keyword`, `syntaxId`, `op`, `method`, `body`, `func`, `callee`, `object`, `index`, `target`, `left`, `right`, `operand`, `expression`, `condition`, `block`, `thenBlock`, `elseBlock`, `thenValue`, `elseValue`, `type_`, `returnType`, `base`, `vararg`, `start`, `limit`, `step`, `value`, `statements`, `values`, `targets`, `args`, `items`, `segments`, `fields`, `parameters`, `paramTypes`, `generics`, `arguments`, `iterators`, `elseIfs`, `variables`, `variable`, `selfVariable`, `isWrite`, `isRead`, `isConst`, `assignsConst`, `exported`, `isVararg`, `suffix`, `nameRange`, `keywordRange`, `firstSegmentRange`, `nameLocation`, `cst`, `parseResult`, `low`, `high`, `quoteStyle`, `blockDepth`, `functionDepth`, `loopDepth`, `upvalue`, `captured`, `expressions`, `messageIndex`, `attributeDetails`.

### ErrorRecord

```lua
{
	message = string,
	hint = string?,
	location = Location?,
	kind = string?,
}
```

### Comment

```lua
{
	text = string,
	raw = string,
	isLong = boolean,
	startIndex = number,
	endIndex = number,
	location = Location,
}
```

### HotComment

```lua
{
	name = string,
	value = string?,
	location = Location?,
	comment = Comment,
	header = boolean?,
}
```

### Token

```lua
{
	kind = number,
	startIndex = number,
	endIndex = number,
	line = number,
	column = number,
	endLine = number,
	endColumn = number,
	value = number | string | nil,
	raw = string,
	parseResult = string?,
	isInteger = boolean?,
	low = number?,
	high = number?,
	quoteStyle = string?,
	blockDepth = number?,
}
```

### Variable

```lua
{
	id = number,
	name = string,
	kind = symbol,
	reads = number,
	writes = number,
	references = { Node },
	scopeDepth = number,
	location = Location?,
	nameRange = { number }?,
	shadows = Variable?,
	functionDepth = number?,
	loopDepth = number?,
	captured = boolean?,
	declaration = Node?,
	type_ = Node?,
	constant = boolean?,
	constWrites = number?,
	exported = boolean?,
	extraNameRanges = { { number } }?,
	implicit = boolean?,
}
```

### Edit

```lua
{
	startIndex = number, -- 1-based byte index
	endIndex = number,   -- 1-based byte index, inclusive
	text = string,
}
```

### RequireInfo

```lua
{
	node = Node,
	argument = Node?,
	raw = string,
	path = string?,
	kind = symbol,
	location = Location?,
	line = number,
	column = number,
	target = string?,
	confidence = symbol?,
}
```

### GlobalInfo

```lua
{
	name = string,
	reads = number,
	writes = number,
	references = { Node },
}
```

### TypeAnnotation

```lua
{
	kind = symbol,
	name = string?,
	type_ = Node,
	text = string,
	variable = Variable?,
	owner = Node,
	inferred = boolean,
}
```

### Issue

```lua
{
	kind = symbol?,
	reason = symbol?,
	severity = symbol?,
	confidence = symbol?,
	message = string,
	title = string?,
	ruleId = string?,
	fileId = string?,
	name = string?,
	location = Location?,
	node = Node?,
	variable = Variable?,
	shadowed = Variable?,
	rule = Rule?,
	edits = Edit | { Edit } | nil,
	[string] = any, -- extra fields are kept
}
```

### ComplexityStats

```lua
{
	lines = number,
	bytes = number,
	statements = number,
	functions = number,
	loops = number,
	branches = number,
	maxNesting = number,
	score = number,
}
```

### FileStats and ProjectStats

```lua
FileStats = {
	id = string,
	lines = number,
	bytes = number,
	statements = number,
	functions = number,
	loops = number,
	branches = number,
	maxNesting = number,
	score = number,
}

ProjectStats = {
	files = { FileStats },
	total = {
		files = number,
		lines = number,
		bytes = number,
		statements = number,
		functions = number,
		loops = number,
		branches = number,
		maxNesting = number,
	},
}
```

### ProjectFile and RequireEdge

```lua
ProjectFile = {
	id = string,
	source = string,
	doc = Doc,
	requires = { RequireInfo },
	dependencies = { string },
	dependents = { string },
}

RequireEdge = {
	from = string,
	to = string?,
	raw = string,
	path = string?,
	kind = symbol,
	line = number,
	column = number,
	location = Location?,
	confidence = symbol,
	node = Node?,
	argument = Node?,
}
```

### DuplicateGroup

```lua
{
	issue = symbol, -- Issues.DuplicateFunction
	kind = symbol,
	severity = symbol,
	text = string,
	locations = { { fileId = string, location = Location, node = Node } },
	files = { [string]: boolean },
	message = string,
}
```

### ModuleTypeInfo and InferredType

```lua
InferredType = {
	type_ = Node,
	text = string,
	exported = boolean?,
}

ModuleTypeInfo = {
	fileId = string,
	exportType = InferredType,
	exported = boolean,
	annotations = { TypeAnnotation },
}
```

### Rule records

```lua
RuleSpec = {
	id = string,
	title = string?,
	description = string?,
	severity = symbol?,
	confidence = symbol?,
	appliesTo = (symbol | { symbol } | PatternPredicate)?,
	check = (RuleContext, Node) -> Issue | { Issue } | string | nil,
	fix = ((RuleContext, Issue, Node?) -> Edit | { Edit } | nil)?,
}

Rule = {
	id = string,
	title = string,
	description = string?,
	severity = symbol,
	confidence = symbol,
	appliesTo = any?,
	kinds = { symbol }?,
	wildcard = boolean?,
	predicate = PatternPredicate?,
	check = function,
	fix = function?,
}
```

### Pack and feature records

```lua
SyntaxFeatureSpec = {
	id = string,
	title = string?,
	description = string?,
	parseCondition = ((ParserState, string?) -> ConditionHookResult?)?,
	parseStatement = ((ParserState) -> Node?)?,
	parsePrefix = ((ParserState) -> Node?)?,
}

PackSpec = {
	id = string,
	title = string?,
	description = string?,
	rules = RuleSpec | { RuleSpec }?,
	syntax = SyntaxFeatureSpec | { SyntaxFeatureSpec }?,
}

Resolution = {
	packs = { Pack },
	rules = { Rule },
	syntax = { SyntaxFeature },
}
```

### RuleContext

```lua
{
	doc = Doc,
	source = string,
	Enums = EnumsTable,
	resolution = Resolution,
	options = Options,
	Parent = function,
	Text = function,
	Find = function,
	IsInside = function,
	Children = function,
	Apply = function,
	Replace = function,
	Remove = function,
	InsertBefore = function,
	InsertAfter = function,
}
```

### ParseResult and ParseFragment

```lua
ParseResult = {
	source = string,
	root = Node,
	errors = { ErrorRecord },
	comments = { Comment },
	variables = { Variable },
	tokens = { Token },
	tokenCount = number,
	aborted = boolean,
}

ParseFragment = {
	resumePosition = Position?,
	localStack = { string }?,
}
```

## Method index

### Doc

Tree: `Walk`, `Find`, `Is`, `Parent`, `At`, `Text`.

Edits: `Replace`, `Remove`, `InsertBefore`, `InsertAfter`, `Apply`, `FormatEdit`, `Reparse`, `RenameVariable`, `RenameGlobal`.

Output: `Unparse`.

Analysis: `Variables`, `TypeAnnotations`, `Globals`, `Functions`, `Calls`, `Requires`, `UnusedVariables`, `Audit`, `Shadowing`, `Unreachable`, `Complexity`.

Rules: `RunRules`, `FixRules`.

### Project

Lifecycle: `ParseAll`, `UpdateFile`.

Access: `Files`, `File`, `Relations`.

Graph: `Dependencies`, `Dependents`, `Cycles`, `Orphans`, `Unused`, `Path`, `Find`, `CommonDeps`, `Impact`, `TopoOrder`.

Edits and analysis: `RenameGlobal`, `UnusedVariables`, `Audit`, `RunRules`, `FixRules`, `InferTypes`, `ModuleType`, `Stats`, `Duplicates`.

### Rules module

Values: `Context`, `Pattern`, `packs`, `builtin`.

Functions: `define`, `pack`, `pattern`, `resolve`, `syntaxFor`, `run`, `edits`, `fix`.

Pattern helpers: `Pattern.compile`, `Pattern.all`, `Pattern.any`, `Pattern.field`, `Pattern.negate`.

### Edits module

`replace`, `remove`, `insertBefore`, `insertAfter`, `range`, `format`.

## See also

- [Documents](./documents.md): parse options and Doc fields.
- [Rules](./rules.md): rule fields and context.
- [Project](./project.md): project queries and resolution.
- [LewaParser API](/api/LewaParser): generated class reference.
