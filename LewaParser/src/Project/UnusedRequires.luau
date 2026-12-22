-- Finds resolved requires whose local binding is never read.
local Types = require(script.Parent.Parent.Types)

local UnusedRequires = {}

-- Returns issue records for requires assigned to a local that is never read.
type EnumsView = {
	Confidence: { Exact: Types.Symbol },
	Statements: { Local: Types.Symbol, Assign: Types.Symbol },
	Expressions: { Local: Types.Symbol },
	Issues: { UnusedRequiredModule: Types.Symbol },
	Reasons: { NeverRead: Types.Symbol },
	Severity: { Warning: Types.Symbol },
}

function UnusedRequires.compute(project: Types.ProjectLike): { Types.Issue }
	local E = project.Enums :: EnumsView
	local results = {}
	local edges = project.edges
	for i = 1, #edges do
		local edge = edges[i]
		if edge.to and edge.confidence == E.Confidence.Exact then
			local file = project.files[edge.from]
			local doc = file and file.doc
			local call = edge.node
			if doc and call then
				local parent = doc:Parent(call)
				local used = true -- unknown usage is not reported
				local variable: Types.Variable? = nil
				local values = parent and (parent.values :: { Types.Node })
				if parent and parent.kind == E.Statements.Local and #values == 1 and #(parent.variables :: { Types.Variable }) == 1 and values[1] == call then
					variable = (parent.variables :: { Types.Variable })[1]
					used = variable.reads > 0 or variable.exported == true
				elseif parent and parent.kind == E.Statements.Assign and #values == 1 and #(parent.targets :: { Types.Node }) == 1 and values[1] == call then
					local target = (parent.targets :: { Types.Node })[1]
					if target.kind == E.Expressions.Local then
						variable = target.variable :: Types.Variable?
						used = variable ~= nil and (variable.reads > 0 or variable.exported == true)
					end
				end
				if variable and not used then
					results[#results + 1] = {
						fileId = edge.from,
						target = edge.to,
						issue = E.Issues.UnusedRequiredModule,
						kind = E.Issues.UnusedRequiredModule,
						reason = E.Reasons.NeverRead,
						severity = E.Severity.Warning,
						name = variable.name,
						variable = variable,
						raw = edge.raw,
						path = edge.path,
						node = call,
						location = edge.location,
						message = `module '{edge.path or edge.raw}' is required but never used`,
					}
				end
			end
		end
	end
	return results
end

return UnusedRequires
