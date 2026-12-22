-- Finds declared locals, parameters, and local functions that are never read.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)

local UnusedVariables = {}

local function matchesIgnore(name: string, pattern: string?): boolean
	if not pattern or pattern == "" then
		return false
	end
	return string.find(name, pattern) ~= nil
end

local function inside(node: Types.Node, container: Types.Node): boolean
	return node.startIndex >= container.startIndex and node.endIndex <= container.endIndex
end

function UnusedVariables.compute(doc: Types.DocLike): { Types.Issue }
	local ignorePattern = doc.options and doc.options.ignorePattern or "^_"
	local results: { Types.Issue } = {}
	local variables = doc.variables
	for i = 1, #variables do
		local variable = variables[i]
		if not variable.implicit and not variable.exported and not matchesIgnore(variable.name, ignorePattern) then
			local kind = variable.kind
			local issue: Types.Issue? = nil
			local declaration = variable.declaration
			local isFunction = kind == E.VariableKinds.LocalFunction
				or (kind == E.VariableKinds.Const and declaration ~= nil and declaration.kind == E.Statements.LocalFunction)
			if isFunction then
				-- Reads inside the function itself do not count as use.
				local func = declaration and (declaration.func :: Types.Node?)
				local external = 0
				local references = variable.references
				for j = 1, #references do
					if not func or not inside(references[j], func) then
						external += 1
						break
					end
				end
				if external == 0 then
					issue = {
						kind = E.Issues.UnusedFunction,
						reason = E.Reasons.NeverRead,
						name = variable.name,
						variable = variable,
						location = variable.location,
						message = `local function '{variable.name}' is never used`,
					}
				end
			elseif kind == E.VariableKinds.Parameter then
				if variable.reads == 0 then
					issue = {
						kind = E.Issues.UnusedParameter,
						reason = E.Reasons.NeverRead,
						name = variable.name,
						variable = variable,
						location = variable.location,
						message = `parameter '{variable.name}' is never used`,
					}
				end
			else
				if variable.reads == 0 then
					local reason = if variable.writes > 0
						then E.Reasons.AssignedButNotUsed
						else E.Reasons.NeverRead
					issue = {
						kind = E.Issues.UnusedVariable,
						reason = reason,
						name = variable.name,
						variable = variable,
						location = variable.location,
						message = if reason == E.Reasons.AssignedButNotUsed
							then `variable '{variable.name}' is assigned but never used`
							else `variable '{variable.name}' is never used`,
					}
				end
			end
			if issue then
				issue.severity = E.Severity.Warning
				results[#results + 1] = issue
			end
		end
	end
	table.sort(results, function(a: Types.Issue, b: Types.Issue)
		local la = (a.location :: Types.Location).begin
		local lb = (b.location :: Types.Location).begin
		return la.line < lb.line or (la.line == lb.line and la.column < lb.column)
	end)
	return results
end

return UnusedVariables
