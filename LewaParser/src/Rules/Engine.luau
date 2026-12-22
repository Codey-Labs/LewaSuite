-- Single-walk rule engine. Rules are bucketed by the node kinds they apply to,
-- so one pass over the tree runs every matching rule.
local Types = require(script.Parent.Parent.Types)
local Walk = require(script.Parent.Parent.Doc.Walk)
local Context = require(script.Parent.Context)

local Engine = {}

local function bucket(rules: { Types.Rule }): ({ [Types.Symbol]: { Types.Rule } }, { Types.Rule }, { Types.Rule })
	local byKind: { [Types.Symbol]: { Types.Rule } } = {}
	local wildcard: { Types.Rule } = {}
	local predicates: { Types.Rule } = {}
	for i = 1, #rules do
		local rule = rules[i]
		if rule.predicate then
			predicates[#predicates + 1] = rule
		elseif rule.wildcard then
			wildcard[#wildcard + 1] = rule
		else
			local kinds = rule.kinds :: { Types.Symbol }
			for j = 1, #kinds do
				local kind = kinds[j]
				local list = byKind[kind]
				if not list then
					list = {}
					byKind[kind] = list
				end
				list[#list + 1] = rule
			end
		end
	end
	return byKind, wildcard, predicates
end

local function emit(issues: { Types.Issue }, rule: Types.Rule, node: Types.Node, raw: Types.Issue | string): ()
	local input: Types.Issue | string = raw
	if type(input) ~= "table" then
		input = { message = tostring(input) }
	end
	local rawIssue = input :: Types.Issue
	if rawIssue.kind == nil and rawIssue.message == nil and (rawIssue :: { [number]: Types.Issue })[1] == nil then
		return
	end
	local issue: Types.Issue = table.clone(rawIssue)
	if issue.node == nil then
		issue.node = node
	end
	if issue.message == nil then
		issue.message = rule.title
	end
	issue.ruleId = issue.ruleId or rule.id
	issue.rule = rule
	issue.title = issue.title or rule.title
	issue.severity = issue.severity or rule.severity
	issue.confidence = issue.confidence or rule.confidence
	if issue.location == nil and issue.node ~= nil and issue.node.location ~= nil then
		issue.location = issue.node.location
	end
	issues[#issues + 1] = issue
end

local function applyRule(issues: { Types.Issue }, ctx: Types.RuleContext, rule: Types.Rule, node: Types.Node): ()
	local result = rule.check(ctx, node)
	if result == nil then
		return
	end
	if type(result) ~= "table" then
		emit(issues, rule, node, tostring(result))
		return
	end
	local list = result :: { Types.Issue }
	if list[1] ~= nil then
		for i = 1, #list do
			emit(issues, rule, node, list[i])
		end
	else
		emit(issues, rule, node, result :: Types.Issue)
	end
end

function Engine.run(doc: Types.DocLike, resolution: Types.Resolution, options: Types.Options?): { Types.Issue }
	local rules = resolution.rules
	if #rules == 0 then
		return {}
	end
	local byKind, wildcard, predicates = bucket(rules)
	local ctx = Context.new(doc, resolution, options)
	local issues: { Types.Issue } = {}
	Walk.walk(doc.root, function(node: Types.Node)
		local list = byKind[node.kind]
		if list then
			for i = 1, #list do
				applyRule(issues, ctx, list[i], node)
			end
		end
		for i = 1, #wildcard do
			applyRule(issues, ctx, wildcard[i], node)
		end
		for i = 1, #predicates do
			local rule = predicates[i]
			local predicate = rule.predicate
			if predicate and predicate(node) then
				applyRule(issues, ctx, rule, node)
			end
		end
	end)
	return issues
end

local function addEdits(target: { Types.Edit }, value: Types.EditResult): ()
	if value == nil then
		return
	end
	if type(value) == "table" then
		local maybeEdit = value :: { [string]: Types.NodeValue }
		if maybeEdit.startIndex ~= nil then
			target[#target + 1] = value :: Types.Edit
			return
		end
		local edits = value :: { Types.Edit }
		for i = 1, #edits do
			local edit = edits[i]
			if type(edit) == "table" and (edit :: { [string]: Types.NodeValue }).startIndex ~= nil then
				target[#target + 1] = edit
			end
		end
	end
end

-- Collects the edits produced by rule fix functions.
function Engine.edits(doc: Types.DocLike, issues: { Types.Issue }, resolution: Types.Resolution, options: Types.Options?): { Types.Edit }
	local ctx = Context.new(doc, resolution, options)
	local edits: { Types.Edit } = {}
	for i = 1, #issues do
		local issue = issues[i]
		local rule = issue.rule
		if issue.edits then
			addEdits(edits, issue.edits)
		elseif rule and rule.fix then
			local fix = rule.fix
			local result = fix(ctx, issue, issue.node)
			addEdits(edits, result)
		end
	end
	return edits
end

-- Returns new source text, or nil plus an error message.
-- options.passes (default 1) repeats fix-and-reparse until no change is left.
-- An explicit issue list is used for the first pass only; later passes run all
-- active rules on the reparsed source.
function Engine.fix(doc: Types.DocLike, issues: { Types.Issue }?, resolution: Types.Resolution, options: Types.Options?): (string?, string?)
	local passes = 1
	if options ~= nil and type(options.passes) == "number" and options.passes >= 1 then
		passes = math.floor(options.passes)
	end
	local currentDoc: Types.DocLike = doc
	local currentIssues: { Types.Issue }? = issues
	local source = doc.source
	for pass = 1, passes do
		local list = currentIssues
		if list == nil then
			list = Engine.run(currentDoc, resolution, options)
		end
		local edits = Engine.edits(currentDoc, list, resolution, options)
		if #edits == 0 then
			break
		end
		local newSource, err = currentDoc:Apply(edits)
		if newSource == nil then
			return nil, err
		end
		if newSource == currentDoc.source then
			break
		end
		source = newSource
		if pass < passes then
			-- Doc owns the constructor; reparse through it to avoid a require cycle.
			currentDoc = currentDoc:Reparse(source)
			currentIssues = nil
		end
	end
	return source
end

return Engine
