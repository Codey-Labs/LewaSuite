--!optimize 2
--!strict
--!native

local Syntax = require(script.Parent.Syntax)

local UnaryOp = {
	Not = 0,
	Minus = 1,
	Len = 2,
}

local UnaryOpToToken = {
	[0] = "not ",
	[1] = "-",
	[2] = "#",
}

local BinaryOp = {
	Add = 0,
	Sub = 1,
	Mul = 2,
	Div = 3,
	FloorDiv = 4,
	Mod = 5,
	Pow = 6,
	Concat = 7,
	CompareNe = 8,
	CompareEq = 9,
	CompareLt = 10,
	CompareLe = 11,
	CompareGt = 12,
	CompareGe = 13,
	And = 14,
	Or = 15,
}

local BinaryOpToToken = {
	[0] = " + ",
	[1] = " - ",
	[2] = " * ",
	[3] = " / ",
	[4] = " // ",
	[5] = " % ",
	[6] = " ^ ",
	[7] = " .. ",
	[8] = " ~= ",
	[9] = " == ",
	[10] = " < ",
	[11] = " <= ",
	[12] = " > ",
	[13] = " >= ",
	[14] = " and ",
	[15] = " or ",
}

local QuoteStyle = {
	QuotedSimple = 0,
	QuotedSingle = 1,
	QuotedRaw = 2,
	Unquoted = 3,
}

local QuoteChar = {
	[0] = '"',
	[1] = "'",
}

local IndentSize = 1

local Unparser = {}
Unparser.__index = Unparser

function Unparser.new(indentString: string?)
	local self = setmetatable({}, Unparser)
	self.indentString = indentString or "\t"
	self.indentLevel = 0
	self.output = {}
	return self
end

function Unparser:indent()
	self.indentLevel += 1
end

function Unparser:dedent()
	self.indentLevel -= 1
end

function Unparser:writelnIndented(...)
	self:write(string.rep(self.indentString, self.indentLevel))
	self:writeln(...)
end

function Unparser:write(...)
	local parts = {...}
	for _, part in parts do
		if type(part) == "string" then
			table.insert(self.output, part)
		end
	end
end

function Unparser:writeln(...)
	self:write(...)
	self:write("\n")
	for _ = 1, self.indentLevel do
		self:write(self.indentString)
	end
end

function Unparser:getResult(): string
	return table.concat(self.output)
end

-- String escaping helpers
local function escapeString(str: string, quoteChar: string): string
	local escaped = string.gsub(str, "([" .. quoteChar .. "\\\n\r\t\b\f])", function(c)
		if c == "\\" then return "\\\\"
		elseif c == quoteChar then return "\\" .. quoteChar
		elseif c == "\n" then return "\\n"
		elseif c == "\r" then return "\\r"
		elseif c == "\t" then return "\\t"
		elseif c == "\b" then return "\\b"
		elseif c == "\f" then return "\\f"
		else return c
		end
	end)
	return escaped
end

local function escapeMultilineString(str: string): string
	-- Remove trailing newline if present
	str = string.gsub(str, "\n$", "")
	return str
end

-- Main unparse functions
function Unparser:unparse(node: Syntax.AstNode)
	local kind = node.kind

	if kind == "StatBlock" then
		self:unparseStatBlock(node)
	elseif kind == "StatIf" then
		self:unparseStatIf(node)
	elseif kind == "StatWhile" then
		self:unparseStatWhile(node)
	elseif kind == "StatRepeat" then
		self:unparseStatRepeat(node)
	elseif kind == "StatBreak" then
		self:unparseStatBreak(node)
	elseif kind == "StatContinue" then
		self:unparseStatContinue(node)
	elseif kind == "StatReturn" then
		self:unparseStatReturn(node)
	elseif kind == "StatExpr" then
		self:unparseStatExpr(node)
	elseif kind == "StatLocal" then
		self:unparseStatLocal(node)
	elseif kind == "StatFor" then
		self:unparseStatFor(node)
	elseif kind == "StatForIn" then
		self:unparseStatForIn(node)
	elseif kind == "StatAssign" then
		self:unparseStatAssign(node)
	elseif kind == "StatCompoundAssign" then
		self:unparseStatCompoundAssign(node)
	elseif kind == "StatFunction" then
		self:unparseStatFunction(node)
	elseif kind == "StatLocalFunction" then
		self:unparseStatLocalFunction(node)
	elseif kind == "StatTypeAlias" then
		self:unparseStatTypeAlias(node)
	elseif kind == "StatTypeFunction" then
		self:unparseStatTypeFunction(node)
	elseif kind == "ExprGroup" then
		self:unparseExprGroup(node)
	elseif kind == "ExprConstantNil" then
		self:unparseExprConstantNil(node)
	elseif kind == "ExprConstantBool" then
		self:unparseExprConstantBool(node)
	elseif kind == "ExprConstantNumber" then
		self:unparseExprConstantNumber(node)
	elseif kind == "ExprConstantInteger" then
		self:unparseExprConstantInteger(node)
	elseif kind == "ExprConstantString" then
		self:unparseExprConstantString(node)
	elseif kind == "ExprLocal" then
		self:unparseExprLocal(node)
	elseif kind == "ExprGlobal" then
		self:unparseExprGlobal(node)
	elseif kind == "ExprVarargs" then
		self:unparseExprVarargs(node)
	elseif kind == "ExprCall" then
		self:unparseExprCall(node)
	elseif kind == "ExprIndexName" then
		self:unparseExprIndexName(node)
	elseif kind == "ExprIndexExpr" then
		self:unparseExprIndexExpr(node)
	elseif kind == "ExprFunction" then
		self:unparseExprFunction(node)
	elseif kind == "ExprTable" then
		self:unparseExprTable(node)
	elseif kind == "ExprUnary" then
		self:unparseExprUnary(node)
	elseif kind == "ExprBinary" then
		self:unparseExprBinary(node)
	elseif kind == "ExprTypeAssertion" then
		self:unparseExprTypeAssertion(node)
	elseif kind == "ExprInstantiate" then
		self:unparseExprInstantiate(node)
	elseif kind == "ExprIfElse" then
		self:unparseExprIfElse(node)
	elseif kind == "ExprInterpString" then
		self:unparseExprInterpString(node)
	elseif kind == "TypeReference" then
		self:unparseTypeReference(node)
	elseif kind == "TypeTable" then
		self:unparseTypeTable(node)
	elseif kind == "TypeFunction" then
		self:unparseTypeFunction(node)
	elseif kind == "TypeTypeof" then
		self:unparseTypeTypeof(node)
	elseif kind == "TypeUnion" then
		self:unparseTypeUnion(node)
	elseif kind == "TypeIntersection" then
		self:unparseTypeIntersection(node)
	elseif kind == "TypeSingletonBool" then
		self:unparseTypeSingletonBool(node)
	elseif kind == "TypeSingletonString" then
		self:unparseTypeSingletonString(node)
	elseif kind == "TypeGroup" then
		self:unparseTypeGroup(node)
	elseif kind == "TypeOptional" then
		self:unparseTypeOptional(node)
	elseif kind == "TypePackExplicit" then
		self:unparseTypePackExplicit(node)
	elseif kind == "TypePackVariadic" then
		self:unparseTypePackVariadic(node)
	elseif kind == "TypePackGeneric" then
		self:unparseTypePackGeneric(node)
	else
		error("Unknown node kind: " .. kind)
	end
end

-- Statements
function Unparser:unparseStatBlock(node: Syntax.AstStatBlock)
	for i, stat in ipairs(node.body) do
		self:unparse(stat)
		if i < #node.body then
			self:writeln()
			-- Add blank line between top-level statements (optional)
			if stat.kind == "StatLocalFunction" or stat.kind == "StatFunction" then
				self:writeln()
			end
		end
	end
end

function Unparser:unparseStatIf(node: Syntax.AstStatIf)
	self:write("if ")
	self:unparse(node.condition)
	self:write(" then")

	if #node.thenbody.body > 0 then
		self:writeln()
		self:indent()
		self:unparse(node.thenbody)
		self:dedent()
		self:write(string.rep(self.indentString, self.indentLevel))
	else
		self:write(" ")
	end

	if node.elsebody then
		if node.elsebody.kind == "StatIf" then
			self:write("else")
			self:unparse(node.elsebody)
		else
			self:writeln("else")
			self:indent()
			self:unparse(node.elsebody)
			self:dedent()
			self:write(string.rep(self.indentString, self.indentLevel))
		end
	end

	self:writeln("end")
end

function Unparser:unparseStatWhile(node: Syntax.AstStatWhile)
	self:write("while ")
	self:unparse(node.condition)
	self:write(" do")

	if #node.body.body > 0 then
		self:writeln()
		self:indent()
		self:unparse(node.body)
		self:dedent()
		self:write(string.rep(self.indentString, self.indentLevel))
	else
		self:write(" ")
	end

	self:writeln("end")
end

function Unparser:unparseStatRepeat(node: Syntax.AstStatRepeat)
	self:writeln("repeat")
	self:indent()
	self:unparse(node.body)
	self:dedent()
	self:write(string.rep(self.indentString, self.indentLevel))
	self:write("until ")
	self:unparse(node.condition)
	self:writeln()
end

function Unparser:unparseStatBreak(node: Syntax.AstStatBreak)
	self:write("break")
end

function Unparser:unparseStatContinue(node: Syntax.AstStatContinue)
	self:write("continue")
end

function Unparser:unparseStatReturn(node: Syntax.AstStatReturn)
	self:write("return")
	if #node.list > 0 then
		self:write(" ")
		for i, expr in node.list do
			self:unparse(expr)
			if i < #node.list then
				self:write(", ")
			end
		end
	end
end

function Unparser:unparseStatExpr(node: Syntax.AstStatExpr)
	self:unparse(node.expr)
end

function Unparser:unparseStatLocal(node: Syntax.AstStatLocal)
	local constPrefix = ""
	for _, var in node.vars do
		if var.isConst then
			constPrefix = "const "
			break
		end
	end

	self:write("local " .. constPrefix)

	for i, var in node.vars do
		self:write(var.name)
		if var.annotation then
			self:write(": ")
			self:unparse(var.annotation)
		end
		if i < #node.vars then
			self:write(", ")
		end
	end

	if #node.values > 0 then
		self:write(" = ")
		for i, value in node.values do
			self:unparse(value)
			if i < #node.values then
				self:write(", ")
			end
		end
	end
end

function Unparser:unparseStatFor(node: Syntax.AstStatFor)
	self:write("for ")
	self:write(node.var.name)
	if node.var.annotation then
		self:write(": ")
		self:unparse(node.var.annotation)
	end
	self:write(" = ")
	self:unparse(node.from)
	self:write(", ")
	self:unparse(node.to)
	if node.step then
		self:write(", ")
		self:unparse(node.step)
	end
	self:write(" do")

	if #node.body.body > 0 then
		self:writeln()
		self:indent()
		self:unparse(node.body)
		self:dedent()
		self:write(string.rep(self.indentString, self.indentLevel))
	else
		self:write(" ")
	end

	self:writeln("end")
end

function Unparser:unparseStatForIn(node: Syntax.AstStatForIn)
	self:write("for ")
	for i, var in node.vars do
		self:write(var.name)
		if var.annotation then
			self:write(": ")
			self:unparse(var.annotation)
		end
		if i < #node.vars then
			self:write(", ")
		end
	end
	self:write(" in ")
	for i, value in node.values do
		self:unparse(value)
		if i < #node.values then
			self:write(", ")
		end
	end
	self:write(" do")

	if #node.body.body > 0 then
		self:writeln()
		self:indent()
		self:unparse(node.body)
		self:dedent()
		self:write(string.rep(self.indentString, self.indentLevel))
	else
		self:write(" ")
	end

	self:writeln("end")
end

function Unparser:unparseStatAssign(node: Syntax.AstStatAssign)
	for i, var in node.vars do
		self:unparse(var)
		if i < #node.vars then
			self:write(", ")
		end
	end
	self:write(" = ")
	for i, value in node.values do
		self:unparse(value)
		if i < #node.values then
			self:write(", ")
		end
	end
end

function Unparser:unparseStatCompoundAssign(node: Syntax.AstStatCompoundAssign)
	self:unparse(node.var)
	self:write(BinaryOpToToken[node.op]:gsub(" ", ""))
	self:unparse(node.value)
end

function Unparser:unparseStatFunction(node: Syntax.AstStatFunction)
	self:write("function ")
	self:unparse(node.name)
	self:unparse(node.func)
	self:writeln()  -- Add newline after function
end

function Unparser:unparseStatLocalFunction(node: Syntax.AstStatLocalFunction)
	self:write("local function ")
	if node.name then
		self:write(node.name.name)
	end
	self:unparse(node.func)
	self:writeln()  -- Add newline after function
end

function Unparser:unparseStatTypeAlias(node: Syntax.AstStatTypeAlias)
	if node.exported then
		self:write("export ")
	end
	self:write("type ")
	self:write(node.name)

	if #node.generics > 0 or #node.genericPacks > 0 then
		self:write("<")
		for i, generic in node.generics do
			self:write(generic.name)
			if generic.defaultValue then
				self:write(" = ")
				self:unparse(generic.defaultValue)
			end
			if i < #node.generics or #node.genericPacks > 0 then
				self:write(", ")
			end
		end
		for i, genericPack in node.genericPacks do
			self:write(genericPack.name)
			self:write("...")
			if genericPack.defaultValue then
				self:write(" = ")
				self:unparse(genericPack.defaultValue)
			end
			if i < #node.genericPacks then
				self:write(", ")
			end
		end
		self:write(">")
	end

	self:write(" = ")
	self:unparse(node.type)
	self:writeln()
end

function Unparser:unparseStatTypeFunction(node: Syntax.AstStatTypeFunction)
	if node.exported then
		self:write("export ")
	end
	self:write("type function ")
	self:write(node.name)
	self:unparse(node.body)
end

-- Expressions
function Unparser:unparseExprGroup(node: Syntax.AstExprGroup)
	self:write("(")
	self:unparse(node.expr)
	self:write(")")
end

function Unparser:unparseExprConstantNil(node: Syntax.AstExprConstantNil)
	self:write("nil")
end

function Unparser:unparseExprConstantBool(node: Syntax.AstExprConstantBool)
	self:write(node.value and "true" or "false")
end

function Unparser:unparseExprConstantNumber(node: Syntax.AstExprConstantNumber)
	if node.parseResult == "Imprecise" then
		self:write(string.format("%.0f", node.value))
	else
		self:write(tostring(node.value))
	end
end

function Unparser:unparseExprConstantInteger(node: Syntax.AstExprConstantInteger)
	local value = node.low
	if node.high > 0 then
		value = node.high * 2^32 + node.low
	end
	self:write(tostring(value) .. "i")
end

function Unparser:unparseExprConstantString(node: Syntax.AstExprConstantString)
	if node.quoteStyle == QuoteStyle.Unquoted then
		self:write(node.value)
	elseif node.quoteStyle == QuoteStyle.QuotedRaw then
		self:write("[[" .. escapeMultilineString(node.value) .. "]]")
	else
		local quote = QuoteChar[node.quoteStyle] or '"'
		self:write(quote .. escapeString(node.value, quote) .. quote)
	end
end

function Unparser:unparseExprLocal(node: Syntax.AstExprLocal)
	self:write(node["local"].name)
end

function Unparser:unparseExprGlobal(node: Syntax.AstExprGlobal)
	self:write(node.name)
end

function Unparser:unparseExprVarargs(node: Syntax.AstExprVarargs)
	self:write("...")
end

function Unparser:unparseExprCall(node: Syntax.AstExprCall)
	self:unparse(node.func)

	if #node.typeArguments > 0 then
		self:write("<<")
		for i, typeArg in node.typeArguments do
			if typeArg.type then
				self:unparse(typeArg.type)
			elseif typeArg.typePack then
				self:unparse(typeArg.typePack)
			end
			if i < #node.typeArguments then
				self:write(", ")
			end
		end
		self:write(">>")
	end

	self:write("(")
	for i, arg in node.args do
		self:unparse(arg)
		if i < #node.args then
			self:write(", ")
		end
	end
	self:write(")")
end

function Unparser:unparseExprIndexName(node: Syntax.AstExprIndexName)
	self:unparse(node.expr)
	self:write(node.op == 46 and "." or ":")
	self:write(node.index)
end

function Unparser:unparseExprIndexExpr(node: Syntax.AstExprIndexExpr)
	self:unparse(node.expr)
	self:write("[")
	self:unparse(node.index)
	self:write("]")
end

function Unparser:unparseExprFunction(node: Syntax.AstExprFunction)
	-- Parameters opening
	self:write("(")

	-- Self parameter (for method calls)
	if node.self then
		self:write("self")
		if #node.args > 0 then
			self:write(", ")
		end
	end

	-- Regular arguments
	for i, arg in ipairs(node.args) do
		self:write(arg.name)
		if arg.annotation then
			self:write(": ")
			self:unparse(arg.annotation)
		end
		if i < #node.args then
			self:write(", ")
		end
	end

	-- Vararg (...)
	if node.vararg then
		if #node.args > 0 or node.self then
			self:write(", ")
		end
		self:write("...")
		if node.varargAnnotation then
			self:write(": ")
			self:unparse(node.varargAnnotation)
		end
	end

	-- Parameters closing
	self:write(")")

	-- Return type annotation
	if node.returnAnnotation then
		self:write(": ")
		self:unparse(node.returnAnnotation)
	end

	-- Function body
	self:writeln()
	self:indent()

	-- Unparse each statement in the body
	for i, stat in ipairs(node.body.body) do
		self:write(string.rep(self.indentString, self.indentLevel))
		self:unparse(stat)
		if i < #node.body.body then
			self:writeln()
		end
	end

	-- After the last statement, ensure we're on a new line for "end"
	if #node.body.body > 0 then
		self:writeln()
	end

	self:dedent()

	-- Write the closing "end" WITHOUT extra indentation
	self:write("end")
end

function Unparser:unparseExprTable(node: Syntax.AstExprTable)
	self:write("{")

	if #node.items > 0 then
		self:indent()
		self:writeln()

		for i, item in node.items do
			self:write(string.rep(self.indentString, self.indentLevel))

			if item.kind == "List" then
				self:unparse(item.value)
			elseif item.kind == "Record" then
				self:unparse(item.key)
				self:write(" = ")
				self:unparse(item.value)
			elseif item.kind == "General" then
				self:write("[")
				self:unparse(item.key)
				self:write("] = ")
				self:unparse(item.value)
			end

			if i < #node.items then
				self:write(",")
				self:writeln()
			end
		end

		self:writeln()
		self:dedent()
		self:write(string.rep(self.indentString, self.indentLevel))
	end

	self:write("}")
end

function Unparser:unparseExprUnary(node: Syntax.AstExprUnary)
	local op = UnaryOpToToken[node.op] or "?"
	self:write(op)
	if node.op == UnaryOp.Not then
		self:write(" ")
	end
	self:unparse(node.expr)
end

function Unparser:unparseExprBinary(node: Syntax.AstExprBinary)
	self:unparse(node.left)
	self:write(BinaryOpToToken[node.op])
	self:unparse(node.right)
end

function Unparser:unparseExprTypeAssertion(node: Syntax.AstExprTypeAssertion)
	self:unparse(node.expr)
	self:write(" :: ")
	self:unparse(node.annotation)
end

function Unparser:unparseExprInstantiate(node: Syntax.AstExprInstantiate)
	self:unparse(node.expr)
	self:write("<<")
	for i, typeArg in node.typeArguments do
		if typeArg.type then
			self:unparse(typeArg.type)
		elseif typeArg.typePack then
			self:unparse(typeArg.typePack)
		end
		if i < #node.typeArguments then
			self:write(", ")
		end
	end
	self:write(">>")
end

function Unparser:unparseExprIfElse(node: Syntax.AstExprIfElse)
	self:write("if ")
	self:unparse(node.condition)
	self:write(" then ")
	self:unparse(node.trueExpr)
	if node.hasElse then
		self:write(" else ")
		self:unparse(node.falseExpr)
	end
end

function Unparser:unparseExprInterpString(node: Syntax.AstExprInterpString)
	self:write("`")
	for i, str in node.strings do
		self:write(str)
		if i <= #node.expressions then
			self:write("{")
			self:unparse(node.expressions[i])
			self:write("}")
		end
	end
	self:write("`")
end

-- Types
function Unparser:unparseTypeReference(node: Syntax.AstTypeReference)
	if node.prefix then
		self:write(node.prefix)
		self:write(".")
	end
	self:write(node.name)

	if node.hasParameterList and #node.parameters > 0 then
		self:write("<")
		for i, param in node.parameters do
			if param.type then
				self:unparse(param.type)
			elseif param.typePack then
				self:unparse(param.typePack)
			end
			if i < #node.parameters then
				self:write(", ")
			end
		end
		self:write(">")
	end
end

function Unparser:unparseTypeTable(node: Syntax.AstTypeTable)
	self:write("{")

	if #node.props > 0 or node.indexer then
		self:indent()
		self:writeln()

		for i, prop in node.props do
			self:write(string.rep(self.indentString, self.indentLevel))
			if prop.access ~= "ReadWrite" then
				self:write(prop.access:lower())
				self:write(" ")
			end
			self:write(prop.name.value)
			self:write(": ")
			self:unparse(prop.type)
			if i < #node.props then
				self:write(",")
				self:writeln()
			end
		end

		if node.indexer then
			if #node.props > 0 then
				self:write(",")
				self:writeln()
			end
			self:write(string.rep(self.indentString, self.indentLevel))
			if node.indexer.access ~= "ReadWrite" then
				self:write(node.indexer.access:lower())
				self:write(" ")
			end
			self:write("[")
			self:unparse(node.indexer.indexType)
			self:write("]: ")
			self:unparse(node.indexer.resultType)
		end

		self:writeln()
		self:dedent()
		self:write(string.rep(self.indentString, self.indentLevel))
	end

	self:write("}")
end

function Unparser:unparseTypeFunction(node: Syntax.AstTypeFunction)
	if #node.generics > 0 or #node.genericPacks > 0 then
		self:write("<")
		for i, generic in node.generics do
			self:write(generic.name)
			if i < #node.generics or #node.genericPacks > 0 then
				self:write(", ")
			end
		end
		for i, genericPack in node.genericPacks do
			self:write(genericPack.name)
			self:write("...")
			if i < #node.genericPacks then
				self:write(", ")
			end
		end
		self:write(">")
	end

	self:write("(")
	for i, argType in node.argTypes.types do
		if node.argNames[i] and type(node.argNames[i]) == "table" then
			local name = node.argNames[i] :: Syntax.AstArgumentName
			self:write(name.name)
			self:write(": ")
		end
		self:unparse(argType)
		if i < #node.argTypes.types then
			self:write(", ")
		end
	end
	if node.argTypes.tailType then
		if #node.argTypes.types > 0 then
			self:write(", ")
		end
		self:unparse(node.argTypes.tailType)
	end
	self:write(") -> ")
	self:unparse(node.returnTypes)
end

function Unparser:unparseTypeTypeof(node: Syntax.AstTypeTypeof)
	self:write("typeof(")
	self:unparse(node.expr)
	self:write(")")
end

function Unparser:unparseTypeUnion(node: Syntax.AstTypeUnion)
	for i, type_ in node.types do
		if i > 1 then
			self:write(" | ")
		end
		self:unparse(type_)
	end
end

function Unparser:unparseTypeIntersection(node: Syntax.AstTypeIntersection)
	for i, type_ in node.types do
		if i > 1 then
			self:write(" & ")
		end
		self:unparse(type_)
	end
end

function Unparser:unparseTypeSingletonBool(node: Syntax.AstTypeSingletonBool)
	self:write(node.value and "true" or "false")
end

function Unparser:unparseTypeSingletonString(node: Syntax.AstTypeSingletonString)
	self:write('"' .. escapeString(node.value, '"') .. '"')
end

function Unparser:unparseTypeGroup(node: Syntax.AstTypeGroup)
	self:write("(")
	self:unparse(node.type)
	self:write(")")
end

function Unparser:unparseTypeOptional(node: Syntax.AstTypeOptional)
	self:write("?")
end

function Unparser:unparseTypePackExplicit(node: Syntax.AstTypePackExplicit)
	if #node.types == 1 and not node.tailType then
		self:unparse(node.types[1])
	else
		self:write("(")
		for i, type_ in node.types do
			self:unparse(type_)
			if i < #node.types then
				self:write(", ")
			end
		end
		if node.tailType then
			if #node.types > 0 then
				self:write(", ")
			end
			self:unparse(node.tailType)
		end
		self:write(")")
	end
end

function Unparser:unparseTypePackVariadic(node: Syntax.AstTypePackVariadic)
	self:write("...")
	self:unparse(node.variadicType)
end

function Unparser:unparseTypePackGeneric(node: Syntax.AstTypePackGeneric)
	self:write(node.genericName)
	self:write("...")
end

-- Public API
local function unparse(root: Syntax.AstStatBlock, indentString: string?): string
	local unparser = Unparser.new(indentString)
	unparser:unparse(root)
	return unparser:getResult()
end

return {
	unparse = unparse,
	Unparser = Unparser,
}