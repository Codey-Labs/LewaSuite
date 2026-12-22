-- Shared state given to rule check and fix functions for one document.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Children = require(script.Parent.Parent.Doc.Children)

local Context = {}
Context.__index = Context

function Context.new(doc: Types.DocLike, resolution: Types.Resolution, options: Types.Options?): Types.RuleContext
	return setmetatable({
		doc = doc,
		source = doc.source,
		Enums = E,
		resolution = resolution,
		options = options or doc.options,
	}, Context) :: Types.RuleContext
end

function Context:Parent(node: Types.Node): Types.Node?
	return self.doc:Parent(node)
end

function Context:Text(node: Types.Node?): string
	return self.doc:Text(node)
end

function Context:Find(kind: Types.Symbol | { Types.Symbol }): { Types.Node }
	return self.doc:Find(kind)
end

-- True when the node is `kind` or sits inside a `kind` node.
function Context:IsInside(node: Types.Node, kind: Types.Symbol): boolean
	local current: Types.Node? = node
	while current ~= nil do
		if current.kind == kind then
			return true
		end
		current = self.doc:Parent(current)
	end
	return false
end

-- Direct child nodes of one node, in source order.
function Context:Children(node: Types.Node): { Types.Node }
	local list = {}
	Children.forEach(node, function(child)
		list[#list + 1] = child
	end)
	return list
end

function Context:Apply(edits: { Types.Edit }): (string?, string?)
	return self.doc:Apply(edits)
end

function Context:Replace(node: Types.Node, text: string): Types.Edit
	return self.doc:Replace(node, text)
end

function Context:Remove(node: Types.Node): Types.Edit
	return self.doc:Remove(node)
end

function Context:InsertBefore(node: Types.Node, text: string): Types.Edit
	return self.doc:InsertBefore(node, text)
end

function Context:InsertAfter(node: Types.Node, text: string): Types.Edit
	return self.doc:InsertAfter(node, text)
end

return Context
