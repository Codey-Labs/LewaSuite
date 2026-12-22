-- Collects size and complexity numbers for a document.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Children = require(script.Parent.Parent.Doc.Children)

local Complexity = {}

local statementKinds = {
	[E.Statements.Local] = true,
	[E.Statements.Assign] = true,
	[E.Statements.CompoundAssign] = true,
	[E.Statements.Function] = true,
	[E.Statements.LocalFunction] = true,
	[E.Statements.If] = true,
	[E.Statements.For] = true,
	[E.Statements.ForIn] = true,
	[E.Statements.While] = true,
	[E.Statements.Repeat] = true,
	[E.Statements.Do] = true,
	[E.Statements.Return] = true,
	[E.Statements.Break] = true,
	[E.Statements.Continue] = true,
	[E.Statements.ExprStatement] = true,
	[E.Statements.TypeAlias] = true,
	[E.Statements.TypeFunction] = true,
	[E.Statements.Declare] = true,
}

local loopKinds = {
	[E.Statements.For] = true,
	[E.Statements.ForIn] = true,
	[E.Statements.While] = true,
	[E.Statements.Repeat] = true,
}

local controlKinds = {
	[E.Statements.If] = true,
	[E.Statements.For] = true,
	[E.Statements.ForIn] = true,
	[E.Statements.While] = true,
	[E.Statements.Repeat] = true,
	[E.Expressions.Function] = true,
}

function Complexity.compute(doc: Types.DocLike): Types.ComplexityStats
	local source = doc.source
	local lineCount = 0
	if #source > 0 then
		local _, newlines = string.gsub(source, "\n", "")
		lineCount = newlines + 1
	end

	local stats = {
		lines = lineCount,
		bytes = #source,
		statements = 0,
		functions = 0,
		loops = 0,
		branches = 0,
		maxNesting = 0,
		score = 1,
	}

	local currentNesting = 0
	local visit: (Types.Node, number) -> ()
	local function visitChild(child: Types.Node): ()
		visit(child, currentNesting)
	end
	visit = function(node: Types.Node, nesting: number): ()
		local kind = node.kind
		local nextNesting = nesting
		if controlKinds[kind] then
			nextNesting += 1
			if nextNesting > stats.maxNesting then
				stats.maxNesting = nextNesting
			end
		end
		if statementKinds[kind] then
			stats.statements += 1
		end
		if loopKinds[kind] then
			stats.loops += 1
			stats.branches += 1
		end
		if kind == E.Expressions.Function then
			stats.functions += 1
		elseif kind == E.Statements.If then
			stats.branches += 1 + #(node.elseIfs :: { Types.Node })
		elseif kind == E.Expressions.IfElse then
			stats.branches += 1 + #(node.elseIfs :: { Types.Node })
		end
		local previousNesting = currentNesting
		currentNesting = nextNesting
		Children.forEach(node, visitChild)
		currentNesting = previousNesting
	end
	visit(doc.root, 0)
	stats.score = 1 + stats.branches + stats.loops
	return stats
end

return Complexity
